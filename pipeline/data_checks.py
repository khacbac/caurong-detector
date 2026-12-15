"""Data quality checks, run before every training.

Errors stop the pipeline; warnings are recorded with the run. The checks:

* every image has a label file and every label file an image;
* every image opens, and every label line is ``class cx cy w h`` with a known
  class and a box inside the image;
* no image appears in both train and val (leakage would inflate validation);
* the hand-count table lists frames that exist, with whole, non-negative counts;
* warnings for empty label files, unexpected image sizes and classes with too few
  boxes to learn from (the reason the model lost buses and trucks).

The data fingerprint (a hash of every file) is logged with each MLflow run, so a
change of data is visible when two runs are compared::

    python -m pipeline.data_checks
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
EXPECTED_TILE_SIZE = (480, 500)  # width, height of the 2x-upscaled tiles
MIN_BOXES_PER_CLASS = 20


@dataclass
class DataReport:
    """Outcome of the checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    boxes: dict[str, dict[str, int]] = field(default_factory=dict)  # split -> class name -> boxes
    images: dict[str, int] = field(default_factory=dict)
    eval_frames: int = 0
    fingerprint: str = ""

    @property
    def ok(self) -> bool:
        """True when no check failed."""
        return not self.errors

    def to_dict(self) -> dict:
        """Plain dictionary, for JSON and MLflow."""
        return {**self.__dict__, "ok": self.ok}


def fingerprint(paths: list[Path], root: Path) -> str:
    """SHA-256 over the relative paths and contents of the files, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _check_label_file(path: Path, n_classes: int, report: DataReport) -> list[int]:
    classes = []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        report.warnings.append(f"{path.name}: no boxes")
    for number, line in enumerate(lines, 1):
        parts = line.split()
        where = f"{path.parent.parent.name}/labels/{path.name}:{number}"
        if len(parts) != 5:
            report.errors.append(f"{where}: expected 5 values, found {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            report.errors.append(f"{where}: not numbers")
            continue
        if not 0 <= cls < n_classes:
            report.errors.append(f"{where}: class {cls} outside 0..{n_classes - 1}")
            continue
        if not (0 < w <= 1 and 0 < h <= 1):
            report.errors.append(f"{where}: box size {w:.3f} x {h:.3f} outside (0, 1]")
            continue
        if cx - w / 2 < -0.01 or cx + w / 2 > 1.01 or cy - h / 2 < -0.01 or cy + h / 2 > 1.01:
            report.errors.append(f"{where}: box leaves the image")
            continue
        classes.append(cls)
    return classes


def validate(data_dir: Path = ROOT / "data") -> DataReport:
    """Run every check on ``data_dir`` (train, val, eval and dataset.yaml)."""
    report = DataReport()
    config = yaml.safe_load((data_dir / "dataset.yaml").read_text())
    names = config["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    files: list[Path] = [data_dir / "dataset.yaml"]
    image_hashes: dict[str, str] = {}

    for split in ("train", "val"):
        images = {
            p.stem: p for p in (data_dir / split / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        }
        labels = {p.stem: p for p in (data_dir / split / "labels").glob("*.txt")}
        report.images[split] = len(images)
        if not images:
            report.errors.append(f"{split}: no images")
        for stem in sorted(images.keys() - labels.keys()):
            report.errors.append(f"{split}/images/{stem}: no label file")
        for stem in sorted(labels.keys() - images.keys()):
            report.errors.append(f"{split}/labels/{stem}.txt: no image")
        counts: Counter = Counter()
        for stem, image_path in sorted(images.items()):
            files.append(image_path)
            image = cv2.imread(str(image_path))
            if image is None:
                report.errors.append(f"{split}/images/{image_path.name}: cannot be opened")
                continue
            if image.shape[1::-1] != EXPECTED_TILE_SIZE:
                report.warnings.append(
                    f"{split}/images/{image_path.name}: {image.shape[1]}x{image.shape[0]}, "
                    f"expected {EXPECTED_TILE_SIZE[0]}x{EXPECTED_TILE_SIZE[1]}"
                )
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in image_hashes:
                report.errors.append(
                    f"{split}/images/{image_path.name}: same image as {image_hashes[digest]}"
                )
            image_hashes[digest] = f"{split}/images/{image_path.name}"
            if stem in labels:
                files.append(labels[stem])
                counts.update(_check_label_file(labels[stem], len(names), report))
        report.boxes[split] = {names[c]: n for c, n in sorted(counts.items())}

    totals: Counter = Counter()
    for split_counts in report.boxes.values():
        totals.update(split_counts)
    # Vans are labelled as cars by convention, so only the four project classes are checked.
    for name in ("car", "motor", "bus", "truck"):
        if name in names.values() and totals[name] < MIN_BOXES_PER_CLASS:
            report.warnings.append(
                f"class '{name}': {totals[name]} boxes in train+val, below {MIN_BOXES_PER_CLASS}; "
                "the model is likely to forget it"
            )

    eval_dir = data_dir / "eval"
    rows = list(csv.DictReader((eval_dir / "manual_counts.csv").open()))
    files.append(eval_dir / "manual_counts.csv")
    report.eval_frames = len(rows)
    for row in rows:
        frame = eval_dir / "frames" / f"{row['frame']}.jpg"
        if not frame.exists():
            report.errors.append(f"eval: frame {row['frame']} listed but missing")
        else:
            files.append(frame)
        for cls in ("car", "motorbike"):
            value = row.get(cls, "")
            if not value.isdigit():
                report.errors.append(f"eval: {row['frame']} {cls} count '{value}' is not a whole number >= 0")

    report.fingerprint = fingerprint(files, data_dir)
    return report


def main() -> None:
    """Print the report and exit with 1 when a check fails."""
    report = validate()
    print(json.dumps(report.to_dict(), indent=2))
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
