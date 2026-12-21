"""Pre-training checks for the source baseline with jittered positive crops.

    MIDOG_DATA_ROOT=C:/midogpp_data python scripts/check_positive_crops.py

Checks, without training:

1. every source_train positive box centre is covered by at least one positive crop,
2. every nominal crop contains its trigger box, and the allowed jitter range keeps the
   trigger box inside the crop and inside the image,
3. tissue fraction of the 178 positive crops compared with the 745 source_train grid
   regions (if images are present). If the distributions differ clearly, the script
   proposes low-tissue negative crops,
4. a deterministic simulation of the unchanged sampler for 1500 updates (seed from the
   config, batch 2): batches with a positive item, distinct positive items seen, and
   repeated draws within an epoch.

The result is written to ``outputs/checks/positive_crops_check.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from midogcx.adaptation.trainer import TrainConfig
from midogcx.config import (
    load_config,
    resolve_data_root,
    resolve_path,
    resolve_specimen_path,
)
from midogcx.data.dataset import (
    items_from_regions,
    jittered_origin,
    positive_crop_items,
    positive_enriched_indices,
)
from midogcx.data.images import crop_tissue_fraction, read_rgb, tissue_mask
from midogcx.data.metadata import build_index
from midogcx.data.patches import regions_from_frame
from midogcx.data.splits import load_cohort
from midogcx.utils import save_json

JITTER_EPOCHS_TO_CHECK = (1, 2, 3)
CLEAR_TISSUE_DIFFERENCE = 0.10  # absolute difference in mean or median fraction
TARGET_UPDATES = 1500


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "fraction_below_0.5": float((arr < 0.5).mean()),
        "fraction_below_0.25": float((arr < 0.25).mean()),
    }


def _covered_by(items, index, slide_ids) -> int:
    covered: set[tuple[int, int]] = set()
    for sid in slide_ids:
        pts = index.positives(sid)
        for k, (cx, cy) in enumerate(pts):
            for it in items:
                if it.slide_id != int(sid):
                    continue
                if it.x <= cx < it.x + it.width and it.y <= cy < it.y + it.height:
                    covered.add((int(sid), k))
                    break
    return len(covered)


def _simulate_sampler(items, seed: int, samples_per_epoch: int, batch_size: int, updates: int) -> dict:
    rng = np.random.default_rng(seed)
    positive_indices = [i for i, it in enumerate(items) if it.has_positive]
    positive_set = set(positive_indices)
    seen: set[int] = set()
    seen_at: dict[str, int] = {}
    snapshots = (250, 500, updates)
    done = 0
    batches_with_positive = 0
    total_batches = 0
    epochs = 0
    repeats_per_epoch: list[int] = []
    max_occurrences: list[int] = []
    positive_draws_total = 0
    while done < updates:
        indices = positive_enriched_indices(
            items, samples_per_epoch, 0.5, rng
        )
        epochs += 1
        counts: dict[int, int] = {}
        for i in indices:
            if i in positive_set:
                counts[i] = counts.get(i, 0) + 1
                positive_draws_total += 1
        repeats_per_epoch.append(sum(1 for c in counts.values() if c > 1))
        max_occurrences.append(max(counts.values(), default=0))
        for start in range(0, len(indices), batch_size):
            if done >= updates:
                break
            batch = indices[start : start + batch_size]
            done += 1
            total_batches += 1
            if any(i in positive_set for i in batch):
                batches_with_positive += 1
            seen.update(i for i in batch if i in positive_set)
            for mark in snapshots:
                if done == mark:
                    seen_at[str(mark)] = len(seen)
    distinct_positive = len(seen)
    return {
        "seed": int(seed),
        "updates": int(updates),
        "batch_size": int(batch_size),
        "samples_per_epoch": int(samples_per_epoch),
        "epochs": int(epochs),
        "n_items": len(items),
        "n_positive_items": len(positive_indices),
        "batches_with_positive_item": int(batches_with_positive),
        "batches_total": int(total_batches),
        "fraction_batches_with_positive_item": float(batches_with_positive / max(1, total_batches)),
        "positive_draws_total": int(positive_draws_total),
        "distinct_positive_items_seen_by_update": seen_at,
        "distinct_positive_items_seen_final": int(distinct_positive),
        "fraction_positive_items_seen_final": float(distinct_positive / max(1, len(positive_indices))),
        "epochs_with_repeated_positive_item": int(sum(1 for x in repeats_per_epoch if x > 0)),
        "max_positive_item_draws_in_one_epoch": int(max(max_occurrences, default=0)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/checks/positive_crops_check.json")
    ap.add_argument("--skip-tissue", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    train_cfg = TrainConfig.from_dict(cfg.get("training"))
    patch_size = int(cfg["dataset"]["patch_size"])
    jitter_px = int(train_cfg.positive_crop_jitter_px)
    seed = int(cfg["project"]["seed"])
    batch_size = int(train_cfg.batch_size)
    samples_per_epoch = int(train_cfg.samples_per_epoch)

    index = build_index(resolve_path(cfg, "paths.manifest"), resolve_path(cfg, "paths.annotations"))
    cohort = load_cohort(resolve_path(cfg, "paths.cohort"))
    regions_path = resolve_path(cfg, "paths.regions")
    regions = regions_from_frame(pd.read_csv(regions_path))
    geometry_df = pd.read_csv(regions_path.with_name("geometry.csv"))
    geometry = {
        int(r.slide_id): (int(r.width), int(r.height)) for r in geometry_df.itertuples()
    }
    grid_regions = [r for r in regions if r.role == "source_train"]
    grid_items = items_from_regions(grid_regions)
    source_ids = sorted({it.slide_id for it in grid_items})
    crops = positive_crop_items(
        index, source_ids, geometry, patch_size=patch_size, jitter_px=jitter_px, role="source_train"
    )
    all_items = grid_items + crops

    report: dict = {
        "seed": seed,
        "patch_size": patch_size,
        "jitter_px": jitter_px,
        "n_source_train_slides": len(source_ids),
        "n_grid_regions": len(grid_items),
        "n_positive_crops": len(crops),
        "n_training_items": len(all_items),
    }
    failures: list[str] = []

    # ---- 1. Coverage and crop geometry ------------------------------------------------
    total_positives = 0
    covered_by_crops = 0
    covered_by_grid = 0
    nominal_empty = 0
    bound_violations = 0
    trigger_outside = 0
    jitter_outside = 0
    crop_index = 0
    for sid in source_ids:
        width, height = geometry[sid]
        w, h = min(patch_size, width), min(patch_size, height)
        boxes = index.positive_boxes(sid)
        pts = index.positives(sid)
        total_positives += len(pts)
        for box in boxes:
            if crop_index >= len(crops):
                failures.append("more source_train positive boxes than crops")
                break
            crop = crops[crop_index]
            crop_index += 1
            if crop.slide_id != sid:
                failures.append(f"crop {crop.region_id} is on the wrong slide")
            labels = index.annotations_in_box(sid, crop.x, crop.y, crop.width, crop.height)
            if len(labels["positive_boxes"]) == 0:
                nominal_empty += 1
            x1, y1, x2, y2 = (float(v) for v in box)
            bx1, bx2 = max(0.0, min(x1, x2)), min(float(width), max(x1, x2))
            by1, by2 = max(0.0, min(y1, y2)), min(float(height), max(y1, y2))
            if crop.x_min is not None:
                if not (0 <= crop.x_min <= crop.x <= crop.x_max <= width - w):
                    bound_violations += 1
                if not (crop.x_min <= bx1 and crop.x_max + w >= bx2):
                    trigger_outside += 1
            if crop.y_min is not None:
                if not (0 <= crop.y_min <= crop.y <= crop.y_max <= height - h):
                    bound_violations += 1
                if not (crop.y_min <= by1 and crop.y_max + h >= by2):
                    trigger_outside += 1
            # Check that the trigger box is inside the crop at the nominal origin.
            if not (crop.x <= bx1 and crop.x + crop.width >= bx2 and crop.y <= by1 and crop.y + crop.height >= by2):
                trigger_outside += 1
            for epoch in JITTER_EPOCHS_TO_CHECK:
                jx, jy = jittered_origin(crop, crop_index - 1, epoch, seed)
                if not (jx <= bx1 and jx + crop.width >= bx2 and jy <= by1 and jy + crop.height >= by2):
                    jitter_outside += 1
    covered_by_crops = _covered_by(crops, index, source_ids)
    covered_by_grid = _covered_by(grid_items, index, source_ids)
    report["coverage"] = {
        "n_positive_boxes_source_train": int(total_positives),
        "covered_by_grid_regions": int(covered_by_grid),
        "covered_by_positive_crops": int(covered_by_crops),
        "fraction_covered_by_positive_crops": float(covered_by_crops / max(1, total_positives)),
        "crops_checked_against_boxes": int(crop_index),
        "nominal_crops_without_positive": int(nominal_empty),
        "jitter_bound_violations": int(bound_violations),
        "trigger_outside_crop_or_jitter": int(trigger_outside + jitter_outside),
    }
    if crop_index != len(crops):
        failures.append(f"crop count {len(crops)} does not match positive boxes {crop_index}")
    if covered_by_crops != total_positives:
        failures.append(f"only {covered_by_crops}/{total_positives} positives covered by crops")
    if nominal_empty or bound_violations or trigger_outside or jitter_outside:
        failures.append(
            f"crop geometry problems: empty={nominal_empty}, bounds={bound_violations}, "
            f"trigger={trigger_outside}, jitter={jitter_outside}"
        )

    # ---- 2. Tissue fraction comparison ------------------------------------------------
    data_root = resolve_data_root(cfg)
    have_images = all(resolve_specimen_path(data_root, f"{sid:03d}.tiff").exists() for sid in source_ids)
    tissue: dict = {"images_available": bool(have_images and not args.skip_tissue)}
    if tissue["images_available"]:
        crop_fractions: list[float] = []
        grid_fractions: list[float] = []
        low_tissue_negative_cells = 0
        for sid in source_ids:
            path = resolve_specimen_path(data_root, f"{sid:03d}.tiff")
            rgb = read_rgb(path)
            mask, factor = tissue_mask(rgb, downsample=int(cfg["dataset"]["mask_downsample"]))
            del rgb
            for crop in [c for c in crops if c.slide_id == sid]:
                crop_fractions.append(
                    crop_tissue_fraction(mask, factor, crop.x, crop.y, crop.width, crop.height)
                )
            for region in [r for r in grid_regions if r.slide_id == sid]:
                grid_fractions.append(float(region.tissue_px) / float(region.width * region.height))
            # Count skipped grid cells (fraction below the frozen threshold) with no positive.
            width, height = geometry[sid]
            pts = index.positives(sid)
            min_frac = float(cfg["dataset"]["min_tissue_fraction"])
            for y in range(0, height, patch_size):
                for x in range(0, width, patch_size):
                    w = min(patch_size, width - x)
                    h = min(patch_size, height - y)
                    frac = crop_tissue_fraction(mask, factor, x, y, w, h)
                    if frac >= min_frac:
                        continue
                    has_pos = any(x <= cx < x + w and y <= cy < y + h for cx, cy in pts)
                    if not has_pos and frac > 0.0:
                        low_tissue_negative_cells += 1
        crop_stats = _stats(crop_fractions)
        grid_stats = _stats(grid_fractions)
        mean_diff = abs(crop_stats["mean"] - grid_stats["mean"]) if crop_stats["n"] and grid_stats["n"] else 0.0
        median_diff = abs(crop_stats["median"] - grid_stats["median"]) if crop_stats["n"] and grid_stats["n"] else 0.0
        clear = bool(mean_diff >= CLEAR_TISSUE_DIFFERENCE or median_diff >= CLEAR_TISSUE_DIFFERENCE)
        tissue.update(
            {
                "positive_crops": crop_stats,
                "grid_regions": grid_stats,
                "mean_difference": float(mean_diff),
                "median_difference": float(median_diff),
                "clear_difference_threshold": CLEAR_TISSUE_DIFFERENCE,
                "clear_difference": clear,
                "low_tissue_negative_cells_with_tissue": int(low_tissue_negative_cells),
            }
        )
        if clear:
            tissue["proposal"] = (
                "Positive crops and grid regions differ clearly in tissue fraction. "
                "Propose adding low-tissue negative crops (512x512 crops from source_train slides "
                "with tissue fraction <0.5, no positive centre) to match the background level of "
                f"the positive crops; {low_tissue_negative_cells} candidate skipped grid cells "
                "have tissue fraction <0.5, no positive, and some tissue."
            )
        else:
            tissue["proposal"] = "No clear tissue-fraction difference; no low-tissue negative crops proposed."
    report["tissue_fraction"] = tissue

    # ---- 3. Sampler simulation --------------------------------------------------------
    report["sampler_simulation"] = _simulate_sampler(
        all_items,
        seed=seed,
        samples_per_epoch=samples_per_epoch,
        batch_size=batch_size,
        updates=TARGET_UPDATES,
    )
    report["failures"] = failures
    report["passed"] = bool(not failures)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, out_path)

    print(json.dumps(report, indent=2))
    print(f"\nwrote {out_path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
