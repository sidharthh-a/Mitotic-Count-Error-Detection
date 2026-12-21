"""Pick the training length of a longer source baseline on source slides only.

    python scripts/select_source_checkpoint.py --run-dir outputs/runs/<run> --device cuda

Only the checkpoints listed in ``--eval-updates`` are scored (default: 1000, 2000, 3000
and 4000 updates). For each of them the script:

1. runs whole-slide inference on the five ``source_calib`` and eight ``source_assess``
   breast specimens,
2. locks a threshold on ``source_calib`` with the same sweep as the main experiment,
3. scores ``source_assess`` at that locked threshold.

``target_assess`` (the melanoma assessment specimens) is never read, so the training
length is not chosen on the data the acquisition comparison is assessed on. Among the
checkpoints within 0.01 pooled F1 on ``source_assess`` of the best one, the checkpoint
with the fewest updates wins.

Raw predictions are cached per checkpoint under ``<run-dir>/selection/`` and the result
is rewritten after every checkpoint, so an interrupted run of this script resumes where
it stopped. Results: ``selection/selection.json`` and ``selection/selection.csv``.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from midogcx.config import (
    config_fingerprint,
    load_config,
    resolve_data_root,
    resolve_path,
    resolve_specimen_path,
)
from midogcx.data.metadata import build_index
from midogcx.data.splits import load_cohort
from midogcx.evaluation.evaluate import (
    evaluate_specimens,
    load_predictions,
    save_predictions,
    select_threshold,
)
from midogcx.inference.sliding_window import predict_slide
from midogcx.models.detector import load_checkpoint, read_checkpoint_meta
from midogcx.utils import get_logger, load_json, save_json

CALIB_ROLE = "source_calib"
ASSESS_ROLE = "source_assess"
DEFAULT_EVAL_UPDATES = (1000, 2000, 3000, 4000)
F1_TOLERANCE = 0.01
CRITERION = (
    "highest pooled F1 on source_assess at the threshold chosen on source_calib; "
    "among checkpoints within 0.01 pooled F1 of that best, the one with the fewest updates"
)


def _thresholds(cfg: dict) -> list[float]:
    s = cfg["evaluation"]["threshold_search"]
    return [
        round(float(t), 4)
        for t in np.arange(float(s["start"]), float(s["stop"]) + 1e-9, float(s["step"]))
    ]


def _spacing_table(regions_path: Path) -> dict[int, tuple[float, float]]:
    geo = pd.read_csv(regions_path.with_name("geometry.csv"))
    return {
        int(r.slide_id): (float(r.spacing_x_um), float(r.spacing_y_um)) for r in geo.itertuples()
    }


def _all_checkpoints(run_dir: Path) -> dict[int, Path]:
    """Every saved checkpoint of a run, keyed by update count."""
    found: dict[int, Path] = {}
    for path in sorted(run_dir.glob("checkpoint_u*.pth")):
        match = re.fullmatch(r"checkpoint_u(\d+)\.pth", path.name)
        if match:
            found[int(match.group(1))] = path
    final = run_dir / "checkpoint.pth"
    if final.is_file():
        summary = run_dir / "train_summary.json"
        if summary.is_file():
            final_update = int(load_json(summary).get("updates", 0))
        else:
            final_update = int(read_checkpoint_meta(final).get("meta", {}).get("updates", 0))
        if final_update > 0 and final_update not in found:
            found[final_update] = final
    return found


def _candidate_checkpoints(
    run_dir: Path, eval_updates: list[int] | None
) -> list[tuple[int, Path]]:
    """(update, path) for the requested updates, oldest first.

    With ``eval_updates`` None every available checkpoint is scored.
    """
    available = _all_checkpoints(run_dir)
    if eval_updates is None:
        return sorted(available.items())
    wanted = sorted({int(u) for u in eval_updates})
    missing = [u for u in wanted if u not in available]
    if missing:
        raise SystemExit(
            f"requested updates {missing} are not saved under {run_dir}; "
            f"available checkpoints: {sorted(available)}"
        )
    return [(u, available[u]) for u in wanted]


def _near_best(rows: list[dict]) -> tuple[float | None, list[int]]:
    best_f1 = max((r["source_assess_f1"] for r in rows), default=None)
    if best_f1 is None:
        return None, []
    near = [
        r["update"]
        for r in rows
        if best_f1 - r["source_assess_f1"] <= F1_TOLERANCE + 1e-12
    ]
    return best_f1, near


def _select(rows: list[dict]) -> dict:
    """Fewest updates among the checkpoints within F1_TOLERANCE pooled F1 of the best."""
    best_f1 = max(r["source_assess_f1"] for r in rows)
    near = [r for r in rows if best_f1 - r["source_assess_f1"] <= F1_TOLERANCE + 1e-12]
    return min(near, key=lambda r: (r["update"], -r["source_assess_f1"]))


def _write(out_dir: Path, rows: list[dict], complete: bool, base: dict) -> None:
    best_f1, near = _near_best(rows)
    payload = {
        **base,
        "complete": complete,
        "criterion": CRITERION,
        "f1_tolerance": F1_TOLERANCE,
        "best_source_assess_f1": best_f1,
        "near_best_updates": near,
        "candidates": rows,
        "selected": _select(rows) if rows else None,
    }
    save_json(payload, out_dir / "selection.json")
    pd.DataFrame(rows).to_csv(out_dir / "selection.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--run-dir", required=True, help="training run directory with checkpoints")
    ap.add_argument(
        "--eval-updates",
        nargs="+",
        type=int,
        default=list(DEFAULT_EVAL_UPDATES),
        metavar="UPDATE",
        help="update counts to score (default: 1000 2000 3000 4000)",
    )
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    log = get_logger("select")
    cfg = load_config(args.config, args.set)
    data_root = resolve_data_root(cfg)
    device = args.device or ("cuda" if _cuda() else "cpu")
    cohort = load_cohort(resolve_path(cfg, "paths.cohort"))
    calib_ids = [int(s) for s in cohort.roles.get(CALIB_ROLE, [])]
    assess_ids = [int(s) for s in cohort.roles.get(ASSESS_ROLE, [])]
    if not calib_ids or not assess_ids:
        log.error("cohort has no %s or %s specimens", CALIB_ROLE, ASSESS_ROLE)
        return 2
    if set(calib_ids) & set(assess_ids):
        log.error("%s and %s share specimens; threshold and selection must stay separate", CALIB_ROLE, ASSESS_ROLE)
        return 2

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = Path.cwd() / run_dir
    candidates = _candidate_checkpoints(run_dir, args.eval_updates)
    if not candidates:
        log.error("no checkpoints (checkpoint_u*.pth or checkpoint.pth) under %s", run_dir)
        return 2

    index = build_index(resolve_path(cfg, "paths.manifest"), resolve_path(cfg, "paths.annotations"))
    spacing = _spacing_table(resolve_path(cfg, "paths.regions"))
    infer_cfg = cfg["inference"]
    eval_cfg = cfg["evaluation"]
    thresholds = _thresholds(cfg)
    nms_radius_px = float(infer_cfg["nms_radius_px"])
    match_radius_um = float(eval_cfg["match_radius_um"])
    fingerprint = config_fingerprint(cfg)

    out_dir = run_dir / "selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    slide_ids = calib_ids + assess_ids
    gts = {sid: index.positives(sid) for sid in slide_ids}
    base = {
        "run_dir": str(run_dir),
        "config_fingerprint": fingerprint,
        "roles_scored": {"threshold_and_calibration": CALIB_ROLE, "selection": ASSESS_ROLE},
        "target_roles_used": [],
        "eval_updates": [u for u, _ in candidates],
        "threshold_search": eval_cfg["threshold_search"],
    }
    log.info("scoring %d checkpoints on %d %s + %d %s slides (no target_assess)",
             len(candidates), len(calib_ids), CALIB_ROLE, len(assess_ids), ASSESS_ROLE)

    rows: list[dict] = []
    durations: list[float] = []
    total = len(candidates)
    for position, (update, ckpt) in enumerate(candidates, start=1):
        started = time.time()
        cache = out_dir / f"predictions_u{update}.json"
        meta_file = cache.with_name(cache.stem + "_meta.json")
        expected_meta = {
            "checkpoint": str(ckpt),
            "config_fingerprint": fingerprint,
            "roles": [CALIB_ROLE, ASSESS_ROLE],
            "tile_size": int(infer_cfg["tile_size"]),
            "stride": int(infer_cfg["stride"]),
            "score_floor": float(infer_cfg["score_floor"]),
        }
        if cache.is_file() and meta_file.is_file() and load_json(meta_file) == expected_meta:
            preds = load_predictions(cache)
            log.info("update %d: reusing cached predictions for %d slides", update, len(preds))
        else:
            model, payload = load_checkpoint(ckpt, device=device)
            norm = payload["normalization"]
            preds = {}
            for slide_index, sid in enumerate(slide_ids, start=1):
                path = resolve_specimen_path(data_root, f"{sid:03d}.tiff")
                if not path.exists():
                    log.error("missing specimen %s", path)
                    return 3
                slide_started = time.time()
                preds[int(sid)] = predict_slide(
                    model,
                    path,
                    tile=int(infer_cfg["tile_size"]),
                    stride=int(infer_cfg["stride"]),
                    batch_size=int(infer_cfg["batch_size"]),
                    device=device,
                    mean=norm["mean"],
                    std=norm["std"],
                    score_floor=float(infer_cfg["score_floor"]),
                    nms_radius_px=None,
                )
                log.info(
                    "update %d: slide %d/%d (%03d) %d raw detections in %.1fs",
                    update, slide_index, len(slide_ids), sid,
                    len(preds[int(sid)].scores), time.time() - slide_started,
                )
            save_predictions(list(preds.values()), cache)
            save_json(expected_meta, meta_file)
            log.info("update %d: predicted %d slides", update, len(preds))
            del model

        calib_preds = {sid: preds[sid] for sid in calib_ids}
        assess_preds = {sid: preds[sid] for sid in assess_ids}
        sweep = select_threshold(
            calib_preds,
            calib_ids,
            gt_fn=lambda sid: gts[sid],
            spacing=spacing,
            thresholds=thresholds,
            nms_radius_px=nms_radius_px,
            match_radius_um=match_radius_um,
        )
        threshold = float(sweep["best_threshold"])
        calib = evaluate_specimens(
            calib_preds, calib_ids, gt_fn=lambda sid: gts[sid], spacing=spacing,
            score_threshold=threshold, nms_radius_px=nms_radius_px,
            match_radius_um=match_radius_um, n_boot=0,
        )
        assess = evaluate_specimens(
            assess_preds, assess_ids, gt_fn=lambda sid: gts[sid], spacing=spacing,
            score_threshold=threshold, nms_radius_px=nms_radius_px,
            match_radius_um=match_radius_um, n_boot=0,
        )
        row = {
            "update": update,
            "checkpoint": str(ckpt),
            "threshold": threshold,
            "source_calib_f1": calib["pooled"]["f1"],
            "source_calib_precision": calib["pooled"]["precision"],
            "source_calib_recall": calib["pooled"]["recall"],
            "source_assess_f1": assess["pooled"]["f1"],
            "source_assess_precision": assess["pooled"]["precision"],
            "source_assess_recall": assess["pooled"]["recall"],
            "source_assess_tp": assess["pooled"]["tp"],
            "source_assess_fp": assess["pooled"]["fp"],
            "source_assess_fn": assess["pooled"]["fn"],
            "source_assess_mae": assess["counting"]["mae"],
            "source_assess_bias": assess["counting"]["mean_signed_bias"],
        }
        rows.append(row)
        _write(out_dir, rows, complete=False, base=base)
        log.info(
            "update %d: threshold %.2f | calib F1 %.3f | assess F1 %.3f (P %.3f R %.3f)",
            update, threshold, row["source_calib_f1"], row["source_assess_f1"],
            row["source_assess_precision"], row["source_assess_recall"],
        )
        durations.append(time.time() - started)
        remaining = total - position
        if remaining > 0:
            per_checkpoint = sum(durations) / len(durations)
            print(
                f"checkpoint {update} took {durations[-1]:.0f}s | estimated time per checkpoint: "
                f"{per_checkpoint:.0f}s ({per_checkpoint / 60:.1f} min) | {remaining} left "
                f"-> about {per_checkpoint * remaining / 60:.1f} min",
                flush=True,
            )

    _write(out_dir, rows, complete=True, base=base)
    best = _select(rows)
    best_f1, near = _near_best(rows)
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nbest source_assess F1 {best_f1:.3f}; checkpoints within {F1_TOLERANCE:.2f}: {near}")
    print(f"selected update {best['update']}: {best['checkpoint']}")
    print(
        f"  source_assess F1 {best['source_assess_f1']:.3f}, "
        f"source_calib F1 {best['source_calib_f1']:.3f}, threshold {best['threshold']:.2f}"
    )
    log.info("criterion: %s", CRITERION)
    log.info("wrote %s", out_dir / "selection.json")
    return 0


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


if __name__ == "__main__":
    sys.exit(main())
