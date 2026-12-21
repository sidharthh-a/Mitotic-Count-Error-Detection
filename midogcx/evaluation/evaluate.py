"""Turning raw detector output into scoring results.

Pipeline per specimen (order matters and is fixed for every strategy):

1. apply a strict ``score > threshold`` filter (matches the official evaluator),
2. suppress duplicates across the whole specimen by centre distance,
3. match the surviving centres to ground-truth centres one-to-one within 7.5 um,
4. record TP/FP/FN, counts, count error and signed bias.

Thresholds are selected on ``source_calib`` specimens only. Target assessment specimens
are never used to choose a threshold, a strategy or a hyperparameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from ..utils import load_json, save_json
from .matching import MatchResult, match_points
from .metrics import SpecimenMetrics, aggregate_metrics
from .nms import nms_keep


@dataclass
class SlidePrediction:
    slide_id: int
    points: np.ndarray  # (N, 2) pixel centres
    scores: np.ndarray  # (N,)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 2)
        self.scores = np.asarray(self.scores, dtype=float).reshape(-1)
        if len(self.points) != len(self.scores):
            raise ValueError("points and scores must have the same length")

    def to_dict(self) -> dict:
        return {
            "slide_id": int(self.slide_id),
            "points": self.points.tolist(),
            "scores": self.scores.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "SlidePrediction":
        return cls(
            slide_id=int(payload["slide_id"]),
            points=np.asarray(payload.get("points", []), dtype=float),
            scores=np.asarray(payload.get("scores", []), dtype=float),
        )


def save_predictions(predictions: Iterable[SlidePrediction], path) -> None:
    """Persist raw predictions so any threshold can be reapplied without re-inference."""
    save_json({"predictions": [p.to_dict() for p in predictions]}, path)


def load_predictions(path) -> dict[int, SlidePrediction]:
    payload = load_json(path)
    return {int(p["slide_id"]): SlidePrediction.from_dict(p) for p in payload["predictions"]}


def evaluate_slide(
    prediction: SlidePrediction,
    gt_xy: np.ndarray,
    spacing_um: tuple[float, float],
    score_threshold: float,
    nms_radius_px: float,
    match_radius_um: float = 7.5,
) -> tuple[SpecimenMetrics, MatchResult]:
    """Score one specimen and return both the metrics row and the raw match detail."""
    kept_points, kept_scores = nms_keep(
        prediction.points, prediction.scores, radius=nms_radius_px, threshold=score_threshold
    )
    result = match_points(
        kept_points, np.asarray(gt_xy, dtype=float), radius_um=match_radius_um, spacing_um=spacing_um
    )
    metrics = SpecimenMetrics(
        slide_id=int(prediction.slide_id),
        n_pred=result.n_pred,
        n_gt=result.n_gt,
        true_positives=result.true_positives,
        false_positives=result.false_positives,
        false_negatives=result.false_negatives,
        mean_match_distance_um=result.mean_match_distance_um,
    )
    return metrics, result


def average_precision_specimens(
    predictions: dict[int, SlidePrediction],
    slide_ids: Iterable[int],
    gt_fn: Callable[[int], np.ndarray],
    spacing: dict[int, tuple[float, float]],
    nms_radius_px: float,
    match_radius_um: float = 7.5,
) -> dict:
    """Threshold-free average precision for a fixed specimen list.

    Per specimen: whole-specimen centre-distance NMS with no score threshold. Then all
    detections from the listed specimens are sorted by score (highest first). Each one
    is matched to its nearest still-unmatched ground-truth centre within the physical
    radius; a match is a true positive, otherwise a false positive. AP is the sum over
    true positives of precision at that point times the increase in recall. Empty cases
    return AP 0.0, matching the project's zero-denominator convention.
    """
    from scipy.spatial import cKDTree

    slide_ids = [int(s) for s in slide_ids]
    gt_um: dict[int, np.ndarray] = {}
    detections: list[tuple[float, int, int, np.ndarray]] = []
    for sid in slide_ids:
        if sid not in predictions:
            raise KeyError(f"no prediction for specimen {sid}")
        gt = np.asarray(gt_fn(sid), dtype=float).reshape(-1, 2)
        scale = np.array([float(spacing[sid][0]), float(spacing[sid][1])], dtype=float)
        if scale.min() <= 0:
            raise ValueError(f"spacing must be positive for specimen {sid}")
        gt_um[sid] = gt * scale
        pred = predictions[sid]
        points, scores = nms_keep(
            pred.points, pred.scores, radius=nms_radius_px, threshold=None
        )
        for i, (point, score) in enumerate(zip(points, scores)):
            detections.append((float(score), sid, i, np.asarray(point, dtype=float) * scale))

    n_gt = sum(len(v) for v in gt_um.values())
    if n_gt == 0 or not detections:
        return {"ap": 0.0, "n_gt": int(n_gt), "n_pred": len(detections), "n_tp": 0}

    trees = {sid: cKDTree(gt_um[sid]) for sid in slide_ids if len(gt_um[sid])}
    used = {sid: np.zeros(len(gt_um[sid]), dtype=bool) for sid in slide_ids}
    detections.sort(key=lambda t: (-t[0], t[1], t[2]))

    tp_flags: list[int] = []
    for _score, sid, _i, point in detections:
        matched = 0
        if len(gt_um[sid]):
            candidates = trees[sid].query_ball_point(point, r=match_radius_um)
            free = [j for j in candidates if not used[sid][j]]
            if free:
                distances = [float(np.linalg.norm(point - gt_um[sid][j])) for j in free]
                j = free[int(np.argmin(distances))]
                used[sid][j] = True
                matched = 1
        tp_flags.append(matched)

    tp_cum = 0
    ap = 0.0
    previous_recall = 0.0
    for i, flag in enumerate(tp_flags, start=1):
        tp_cum += flag
        if flag:
            precision = tp_cum / i
            recall = tp_cum / n_gt
            ap += (recall - previous_recall) * precision
            previous_recall = recall
    return {"ap": float(ap), "n_gt": int(n_gt), "n_pred": len(detections), "n_tp": int(tp_cum)}


def evaluate_specimens(
    predictions: dict[int, SlidePrediction],
    slide_ids: Iterable[int],
    gt_fn: Callable[[int], np.ndarray],
    spacing: dict[int, tuple[float, float]],
    score_threshold: float,
    nms_radius_px: float,
    match_radius_um: float = 7.5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Aggregate metrics over a fixed specimen list.

    A missing prediction for a listed specimen raises: silence there would silently drop a
    hard specimen from the average.
    """
    results: list[SpecimenMetrics] = []
    for sid in slide_ids:
        sid = int(sid)
        if sid not in predictions:
            raise KeyError(f"no prediction for specimen {sid}")
        metrics, _ = evaluate_slide(
            predictions[sid],
            gt_fn(sid),
            spacing_um=spacing[sid],
            score_threshold=score_threshold,
            nms_radius_px=nms_radius_px,
            match_radius_um=match_radius_um,
        )
        results.append(metrics)
    summary = aggregate_metrics(results, n_boot=n_boot, seed=seed)
    summary["score_threshold"] = float(score_threshold)
    summary["nms_radius_px"] = float(nms_radius_px)
    summary["match_radius_um"] = float(match_radius_um)
    return summary


def select_threshold(
    predictions: dict[int, SlidePrediction],
    slide_ids: Iterable[int],
    gt_fn: Callable[[int], np.ndarray],
    spacing: dict[int, tuple[float, float]],
    thresholds: Iterable[float],
    nms_radius_px: float,
    match_radius_um: float = 7.5,
) -> dict:
    """Pick the pooled-F1 maximising threshold on calibration specimens.

    Mirrors the official evaluator, which searches ``0.50 .. 0.99`` and reports the
    threshold that maximises aggregate F1 on the validation set. The range is a caller
    argument here: the project's config starts below the official floor (0.05), because a
    trained head can concentrate scores under 0.50 and a 0.50 floor would then pin the
    choice to the grid's edge. The range actually searched is recorded in the output so it
    is never confused with an official sweep.

    Tie-break: pooled F1 is discrete, so exact ties are common. The **higher** threshold
    wins, i.e. the tie is settled towards fewer and more confident detections. The
    official evaluator's ``argmax`` would keep the first (lowest) maximum instead. This
    is a deliberate, recorded deviation (docs/EVALUATION_PROTOCOL.md), not an accident;
    the full sweep is saved so a reader can apply the other convention offline.
    """
    thresholds = [float(t) for t in thresholds]
    rows = []
    for thr in thresholds:
        summary = evaluate_specimens(
            predictions,
            slide_ids,
            gt_fn=gt_fn,
            spacing=spacing,
            score_threshold=thr,
            nms_radius_px=nms_radius_px,
            match_radius_um=match_radius_um,
            n_boot=0,
        )
        rows.append(
            {
                "threshold": thr,
                "f1": summary["pooled"]["f1"],
                "precision": summary["pooled"]["precision"],
                "recall": summary["pooled"]["recall"],
            }
        )
    best = max(rows, key=lambda r: (r["f1"], r["threshold"]))
    return {
        "best_threshold": best["threshold"],
        "search_range": [min(thresholds), max(thresholds)],
        "criterion": "pooled F1 on the calibration specimens",
        "sweep": rows,
    }
