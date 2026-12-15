"""Count vehicles in frames sampled from a recorded camera video.

The frames are named ``f_0000.jpg``, ``f_0001.jpg`` ... and were taken every
``--step-s`` seconds from the start of the video, for example with::

    for i in $(seq 0 480); do
      ffmpeg -v error -ss $((i*15)) -i video.mp4 -frames:v 1 -q:v 2 frames/f_$(printf %04d $i).jpg
    done

The script writes one CSV row per frame with the camera clock time and the
counts inside the counting zone, using the fastest available engine.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference_service.detector import CLASS_NAMES  # noqa: E402
from inference_service.detector_accelerated import AcceleratedVehicleDetector, select_engine  # noqa: E402


def main() -> None:
    """Parse arguments, run the detector over every frame and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames", type=Path, help="folder with f_NNNN.jpg frames")
    parser.add_argument("--start", default="15:43:49", help="camera clock time of frame 0 (HH:MM:SS)")
    parser.add_argument("--step-s", type=float, default=15.0, help="seconds between frames")
    parser.add_argument("--engine", default="auto")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "video_counts_15s.csv")
    args = parser.parse_args()

    paths = sorted(args.frames.glob("f_*.jpg"))
    if not paths:
        raise SystemExit(f"no f_*.jpg frames in {args.frames}")
    detector = AcceleratedVehicleDetector(select_engine(args.engine), max_batch_frames=args.batch)
    start = dt.datetime.combine(dt.date(2026, 8, 26), dt.time.fromisoformat(args.start))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "video_s", "camera_time", *CLASS_NAMES, "total"])
        for first in range(0, len(paths), args.batch):
            chunk = paths[first : first + args.batch]
            images = [cv2.imread(str(p)) for p in chunk]
            for path, result in zip(chunk, detector.detect_batch(images), strict=True):
                index = int(path.stem.split("_")[1])
                video_s = index * args.step_s
                counts = [result.roi_counts.get(name, 0) for name in CLASS_NAMES]
                clock = (start + dt.timedelta(seconds=video_s)).strftime("%H:%M:%S")
                writer.writerow([index, f"{video_s:.0f}", clock, *counts, sum(counts)])
    elapsed = time.perf_counter() - t0
    print(f"{len(paths)} frames on {detector.engine.name} in {elapsed:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
