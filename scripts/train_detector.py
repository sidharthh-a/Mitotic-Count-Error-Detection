"""Train the source-domain RetinaNet baseline.

    python scripts/train_detector.py --set training.device=cuda training.updates=500

``--set`` takes several ``key=value`` tokens in **one** flag. Repeating the flag keeps only
the last group, which silently drops the earlier overrides. The device value is validated
before any data is read: an unusable device is an error, not a CPU fallback.

Runs from ``data/splits/regions.csv`` + ``outputs/metadata/normalization.json``, so it is
identical on the local CPU (smoke test / tiny run) and on Colab (real run). The checkpoint
records its own architecture, class convention, normalisation and update count; nothing is
inferred later from a filename.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from midogcx.adaptation.trainer import TrainConfig, train_detector
from midogcx.config import config_fingerprint, load_config, resolve_data_root, resolve_path
from midogcx.data.dataset import items_from_regions, positive_crop_items
from midogcx.data.metadata import build_index
from midogcx.data.patches import regions_from_frame
from midogcx.models.detector import DetectorConfig, build_detector, require_device
from midogcx.utils import create_run_dir, get_logger, load_json, save_json, seed_everything


def _validate_device(device: str, log) -> bool:
    """Return True only if ``device`` is usable; log why not otherwise.

    The trainer falls back to CPU when CUDA is unavailable, so two mistakes used to run the
    whole job on the wrong device with no error: an unparsable value (a joined ``--set``
    override such as "cuda training.batch_size=4 ..." arriving as one device string) and a
    CUDA device on a CPU-only torch build. The only symptom was an inexplicably slow run.

    This follows the convention the project already uses for checkpoint reload
    (:func:`midogcx.models.detector.require_device`) and for
    ``scripts/run_acquisition_experiment.py``, which rejects ``--device cuda`` on a CPU
    build, instead of inventing a third policy.
    """
    try:
        torch.device(device)
    except (RuntimeError, ValueError) as exc:
        log.error(
            "invalid training.device %r: %s\n"
            "  Pass one key=value per --set token, e.g. "
            "`--set training.device=cuda training.batch_size=4 training.updates=500`.",
            device,
            exc,
        )
        return False
    try:
        require_device(device)
    except SystemExit as exc:
        log.error("%s", exc)
        return False
    return True


def _resume_run_dir(runs_root: Path, tag: str, explicit: str | None) -> Path:
    """Pick the run directory to resume: an explicit path, else the newest one with tag.

    Only a run that still has ``resume_state.pth`` can be resumed; a finished run removes
    that file, so it is never selected.
    """
    if explicit:
        run_dir = Path(explicit)
        if not run_dir.is_absolute():
            run_dir = Path.cwd() / run_dir
        if not (run_dir / "config.json").is_file():
            raise SystemExit(f"--resume: no run config (config.json) at {run_dir}")
        return run_dir
    candidates = [
        p
        for p in sorted(runs_root.glob(f"*_{tag}_s*")) + sorted(runs_root.glob(f"*_{tag}"))
        if (p / "config.json").is_file() and (p / "resume_state.pth").is_file()
    ]
    if not candidates:
        raise SystemExit(
            f"--resume: no interrupted run (resume_state.pth) with tag {tag!r} under {runs_root}; "
            "run without --resume to start a new one"
        )
    return max(candidates, key=lambda p: p.name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--role", default="source_train", help="cohort role used for fitting")
    ap.add_argument("--tag", default="source_baseline")
    ap.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="RUN_DIR",
        help="resume an interrupted run from its last survival checkpoint (model, optimizer, "
        "schedule position, epoch position and RNG states). With no value, resume the "
        "newest run with this --tag that still has a resume_state.pth; pass a path to pick "
        "one. The same --set values (same config fingerprint) are required.",
    )
    args = ap.parse_args(argv)

    log = get_logger("train")
    cfg = load_config(args.config, args.set)
    train_cfg = TrainConfig.from_dict(cfg["training"])
    train_cfg.seed = int(cfg["project"]["seed"])
    # Before any data I/O: an unusable device is a configuration error, not something to
    # discover after the first training update.
    if not _validate_device(train_cfg.device, log):
        return 2

    data_root = resolve_data_root(cfg)
    index = build_index(resolve_path(cfg, "paths.manifest"), resolve_path(cfg, "paths.annotations"))
    regions = regions_from_frame(pd.read_csv(resolve_path(cfg, "paths.regions")))
    items = [i for i in items_from_regions(regions) if i.role == args.role]
    if not items:
        log.error("no regions with role %r; run scripts/prepare_regions.py first", args.role)
        return 2

    positive_crops_meta = {"enabled": bool(train_cfg.positive_crops), "n_crops": 0, "jitter_px": 0}
    if train_cfg.positive_crops:
        if args.role != "source_train":
            log.error("training.positive_crops is supported only for --role source_train")
            return 2
        geometry_path = resolve_path(cfg, "paths.regions").with_name("geometry.csv")
        geometry_rows = pd.read_csv(geometry_path)
        geometry = {
            int(r.slide_id): (int(r.width), int(r.height)) for r in geometry_rows.itertuples()
        }
        slide_ids = sorted({int(i.slide_id) for i in items})
        crops = positive_crop_items(
            index,
            slide_ids,
            geometry,
            patch_size=int(cfg["dataset"]["patch_size"]),
            jitter_px=int(train_cfg.positive_crop_jitter_px),
            role=args.role,
        )
        fields = [
            "region_id", "slide_id", "x", "y", "width", "height", "has_positive",
            "n_positives", "role", "jitter_px", "x_min", "x_max", "y_min", "y_max",
        ]
        payload = json.dumps(
            [{f: getattr(it, f) for f in fields} for it in crops], sort_keys=True, separators=(",", ":")
        )
        positive_crops_meta = {
            "enabled": True,
            "n_crops": len(crops),
            "n_slides": len(slide_ids),
            "jitter_px": int(train_cfg.positive_crop_jitter_px),
            "patch_size": int(cfg["dataset"]["patch_size"]),
            "selection": "one nominal crop per positive annotation box on source_train slides",
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }
        log.info(
            "added %d positive-centred crops (%d slides, jitter +/-%d px, hash %s)",
            len(crops), len(slide_ids), train_cfg.positive_crop_jitter_px,
            positive_crops_meta["sha256"][:12],
        )
        items = items + crops

    normalization = load_json(resolve_path(cfg, "paths.normalization"))

    runs_root = resolve_path(cfg, "project.outputs") / "runs"
    fingerprint = config_fingerprint(cfg)
    resume_from = None
    if args.resume is not None:
        run_dir = _resume_run_dir(runs_root, args.tag, args.resume)
        saved = load_json(run_dir / "config.json")
        if saved.get("fingerprint") != fingerprint:
            raise SystemExit(
                f"cannot resume {run_dir}: its config fingerprint {saved.get('fingerprint')} "
                f"does not match the current config {fingerprint}; pass the same --set values"
            )
        resume_from = run_dir / "resume_state.pth"
        if not resume_from.is_file():
            raise SystemExit(f"cannot resume {run_dir}: no resume_state.pth in it")
        log.info("resuming run directory: %s (device=%s)", run_dir, train_cfg.device)
    else:
        run_dir = create_run_dir(runs_root, args.tag, train_cfg.seed)
        save_json({"config": cfg, "fingerprint": fingerprint}, run_dir / "config.json")

    # Seed before building: the detection head starts from random weights (COCO has no
    # 2-class head), and without this they depended on process history instead of the
    # seed. train_detector() seeds again before the training loop, so the RNG stream for
    # sampling, augmentation and steps is the same as before.
    seed_everything(train_cfg.seed, deterministic_torch=train_cfg.deterministic)
    log.info("building detector (%s, pretrained=%s) ...", cfg["model"]["arch"], cfg["model"]["pretrained"])
    model = build_detector(DetectorConfig.from_dict(cfg["model"]))
    log.info("initialisation report: %s", getattr(model, "_load_report", {}))

    summary = train_detector(
        model,
        target_items=items,
        index=index,
        data_root=data_root,
        train_cfg=train_cfg,
        run_dir=run_dir,
        detector_cfg=cfg["model"],
        normalization=normalization,
        meta={
            "role": args.role,
            "n_regions": len(items),
            "n_grid_regions": len(items) - positive_crops_meta["n_crops"],
            "positive_crops": positive_crops_meta,
            "config_fingerprint": config_fingerprint(cfg),
            "purpose": "source-domain baseline detector",
        },
        resume_from=resume_from,
    )
    log.info(
        "finished: %d updates in %.1fs (%.2fs/update), checkpoint %s",
        summary["updates"],
        summary["elapsed_s"],
        summary["seconds_per_update"],
        summary["checkpoint"],
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_trace"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
