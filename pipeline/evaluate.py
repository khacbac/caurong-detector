"""Evaluate one model the way the service uses it, and return flat metrics for MLflow.

Three groups of metrics, all computed on data the gate reads:

* **counts** on the 9 hand-counted frames: total error, MAE per frame and
  correlation, for cars and motorbikes;
* **boxes** on the 30 labelled tiles, counting zone only: recall per class,
  precision, recall on the validation tiles alone, and the fairness gap between
  the far and the near side of the junction for motorbikes;
* **robustness**: motorbike count error under three degradations seen in the
  Responsible AI study (dusk, blur, sensor noise).
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from inference_service.detector import VehicleDetector
from responsible_ai import fairness as fair
from responsible_ai.robustness import CONDITIONS

ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS_CHECKS = ("darker -60", "blur 5 px", "noise sd 10")


def load_eval_frames(data_dir: Path = ROOT / "data") -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """Load the hand-counted frames and their counts per class (car, motorbike)."""
    rows = list(csv.DictReader((data_dir / "eval" / "manual_counts.csv").open()))
    frames = [cv2.imread(str(data_dir / "eval" / "frames" / f"{row['frame']}.jpg")) for row in rows]
    hand = {cls: np.array([int(row[cls]) for row in rows]) for cls in ("car", "motorbike")}
    return frames, hand


def count_metrics(detector: VehicleDetector, frames, hand, prefix: str = "") -> dict[str, float]:
    """Total error, MAE per frame and correlation of the zone counts against the hand counts."""
    results = detector.detect_many(frames)
    metrics = {}
    for cls, truth in hand.items():
        predicted = np.array([r.roi_counts[cls] for r in results])
        metrics[f"{prefix}{cls}_count_error"] = float(predicted.sum() / truth.sum() - 1)
        metrics[f"{prefix}{cls}_mae"] = float(np.abs(predicted - truth).mean())
        corr = np.corrcoef(truth, predicted)[0, 1] if predicted.std() > 0 else 0.0
        metrics[f"{prefix}{cls}_r"] = float(corr)
        metrics[f"{prefix}{cls}_total"] = float(predicted.sum())
    return metrics


def box_metrics(model, data_dir: Path = ROOT / "data") -> dict[str, float]:
    """Recall, precision and the far/near fairness gap on the labelled tiles."""
    evaluation = fair.evaluate_tiles(model, data_dir)
    every = [(name, m) for (_, name), m in zip(evaluation["tiles"], evaluation["matches"], strict=True)]
    val = [
        (name, m)
        for (split, name), m in zip(evaluation["tiles"], evaluation["matches"], strict=True)
        if split == "val"
    ]
    metrics: dict[str, float] = {}
    for scope, pairs in (("", every), ("val_", val)):
        for cls, tally in fair.group_recall(pairs, lambda tile, box: box.cls).items():
            if tally.recall is not None:
                metrics[f"{scope}{cls}_recall"] = tally.recall
    for cls, (good, total) in fair.precision_by_class(every).items():
        metrics[f"{cls}_precision"] = good / total if total else 0.0
    sides = fair.group_recall(every, lambda tile, box: f"{box.cls}|{fair.position_of(tile)}")
    far, near = sides.get("motorbike|far side"), sides.get("motorbike|near side")
    if far and near and far.recall is not None and near.recall is not None:
        metrics["motorbike_recall_far"] = far.recall
        metrics["motorbike_recall_near"] = near.recall
        metrics["motorbike_far_near_gap"] = near.recall - far.recall
    return metrics


def robustness_metrics(detector: VehicleDetector, frames, hand) -> dict[str, float]:
    """Motorbike count error under the degradations that hurt counts most."""
    transforms = {name: fn for _, name, fn in CONDITIONS}
    metrics = {}
    for name in ROBUSTNESS_CHECKS:
        results = detector.detect_many([transforms[name](f) for f in frames])
        total = sum(r.roi_counts["motorbike"] for r in results)
        key = name.replace(" ", "_").replace("-", "minus").replace(".", "")
        metrics[f"robust_{key}_motorbike_error"] = float(total / hand["motorbike"].sum() - 1)
    return metrics


def evaluate(
    weights: Path, class_confidence: dict[str, float], data_dir: Path = ROOT / "data"
) -> dict[str, float]:
    """Every metric of one PyTorch or exported model."""
    detector = VehicleDetector(weights, class_confidence=class_confidence)
    frames, hand = load_eval_frames(data_dir)
    metrics = count_metrics(detector, frames, hand)
    metrics.update(box_metrics(detector.model, data_dir))
    metrics.update(robustness_metrics(detector, frames, hand))
    return metrics
