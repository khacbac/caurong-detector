"""Build the image drift reference from frames the model is known to handle well.

The reference is the mean and spread of brightness, contrast and sharpness over:

* the 9 hand-counted evaluation frames (``data/eval/frames``), and
* one frame every ``--step-s`` seconds of the simulator video, which is made of
  real camera frames from the same afternoon.

Run it again whenever the model is retrained on new conditions (night, rain...),
so that those conditions stop counting as drift::

    python scripts/build_drift_reference.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stream_ingestion.drift import LOG_FEATURES, DriftReference, image_features  # noqa: E402


def video_frames(path: Path, step_s: float) -> list:
    """Return one frame every ``step_s`` seconds of the video."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * step_s))
    frames, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            frames.append(frame)
        index += 1
    capture.release()
    return frames


def main() -> None:
    """Compute the features of every reference frame and write the JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data" / "eval" / "frames")
    parser.add_argument("--video", type=Path, default=ROOT / "simulator" / "media" / "sample_caurong.mp4")
    parser.add_argument("--step-s", type=float, default=4.0, help="seconds between video frames")
    parser.add_argument("--out", type=Path, default=ROOT / "monitoring" / "drift_reference.json")
    args = parser.parse_args()

    images = [cv2.imread(str(p)) for p in sorted(args.eval_dir.glob("*.jpg"))]
    n_eval = len(images)
    if args.video.exists():
        images += video_frames(args.video, args.step_s)
    rows = [image_features(img) for img in images if img is not None]
    source = (
        f"{n_eval} eval frames + {len(rows) - n_eval} frames of {args.video.name}, 26/08/2026 15:43-17:56"
    )
    reference = DriftReference.from_features(rows, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reference.save(args.out)
    print(f"{reference.frames} frames -> {args.out}")
    for name in reference.mean:
        scale = " (log)" if name in LOG_FEATURES else ""
        print(f"  {name:<10} mean {reference.mean[name]:8.2f}  std {reference.std[name]:6.2f}{scale}")


if __name__ == "__main__":
    main()
