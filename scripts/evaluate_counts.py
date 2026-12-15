"""Compare the detector's counts in the counting zone with hand counts.

Reads ``data/eval/manual_counts.csv`` (frame, car, motorbike) and the matching
JPEGs in ``data/eval/frames/``, runs the same detector the gRPC service uses and
prints, per class: total error, mean absolute error per frame and the correlation
between model and hand counts.

Example:
    python scripts/evaluate_counts.py --model models/best.pt

"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference_service.detector import VehicleDetector, parse_class_confidence  # noqa: E402


def main() -> None:
    """Run the evaluation and print a small report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    parser.add_argument("--eval-dir", default=str(ROOT / "data" / "eval"))
    parser.add_argument("--thresholds", default="", help='e.g. "car=0.45,motorbike=0.25"')
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    detector = VehicleDetector(
        args.model, device=args.device, class_confidence=parse_class_confidence(args.thresholds)
    )
    eval_dir = Path(args.eval_dir)
    rows = list(csv.DictReader((eval_dir / "manual_counts.csv").open()))
    manual = {cls: [] for cls in ("car", "motorbike")}
    model = {cls: [] for cls in ("car", "motorbike")}
    print(f"{'frame':<10} {'car hand/model':>15} {'moto hand/model':>16}")
    for row in rows:
        image = cv2.imread(str(eval_dir / "frames" / f"{row['frame']}.jpg"))
        counts = detector.detect(image).roi_counts
        for cls in manual:
            manual[cls].append(int(row[cls]))
            model[cls].append(counts[cls])
        print(
            f"{row['frame']:<10} {row['car']:>7}/{counts['car']:<7} "
            f"{row['motorbike']:>8}/{counts['motorbike']:<7}"
        )
    print(f"\nthresholds: {detector.class_confidence}")
    for cls in manual:
        hand, pred = np.array(manual[cls]), np.array(model[cls])
        bias = pred.sum() / hand.sum() - 1
        mae = np.abs(pred - hand).mean()
        corr = np.corrcoef(hand, pred)[0, 1]
        print(
            f"{cls:<10} total {pred.sum()} vs {hand.sum()} ({bias:+.0%}), MAE {mae:.1f}/frame, r={corr:.2f}"
        )


if __name__ == "__main__":
    main()
