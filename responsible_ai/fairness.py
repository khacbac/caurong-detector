"""Fairness: does the model serve every road user equally well.

A vehicle counter is "fair" when its errors do not fall on one group of road
users more than another. For this camera the groups that matter are:

* **vehicle class** - motorbikes, cars, buses and trucks;
* **apparent size** - a motorbike far from the camera is only 6-10 px long;
* **position** - the far side of the junction (top tiles) against the near side;
* **traffic density** - quiet frames against frames packed with waiting motorbikes.

The first three are measured box by box on the 30 hand-corrected tiles
(``data/train`` and ``data/val``), the last on the 9 hand-counted frames.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from matplotlib.path import Path as PolygonPath

from inference_service.detector import (
    CLASS_NAMES,
    DEFAULT_CLASS_CONFIDENCE,
    ROI_POLYGON,
    TILE_ORIGIN,
    TILE_SCALE,
    TILE_SIZE,
    VISDRONE_TO_PROJECT,
    class_mapping,
)

#: Size groups on the longer box side, in pixels of the 1290x725 reference frame.
SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("< 10 px", 0.0, 10.0),
    ("10-14 px", 10.0, 14.0),
    ("14-20 px", 14.0, 20.0),
    (">= 20 px", 20.0, float("inf")),
)


@dataclass(frozen=True)
class Box:
    """One labelled or predicted vehicle on a tile, in tile pixels."""

    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def frame_size(self) -> float:
        """Longer side in pixels of the reference frame (tiles are upscaled by TILE_SCALE)."""
        return max(self.x2 - self.x1, self.y2 - self.y1) / TILE_SCALE


def size_bucket(size: float) -> str:
    """Name of the size group a box of ``size`` reference-frame pixels falls in."""
    for name, low, high in SIZE_BUCKETS:
        if low <= size < high:
            return name
    raise ValueError(f"negative size {size}")


def load_labels(path: Path, width: int, height: int) -> list[Box]:
    """Read a YOLO label file in VisDrone ids and keep the project's vehicle classes."""
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        project = VISDRONE_TO_PROJECT.get(int(cls))
        if project is None:
            continue
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        boxes.append(Box(CLASS_NAMES[project], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Match:
    """Result of matching predictions to labels on one tile."""

    hits: list[tuple[Box, Box]] = field(default_factory=list)  # (label, prediction), same class
    missed: list[Box] = field(default_factory=list)  # labels with no prediction
    false: list[Box] = field(default_factory=list)  # predictions with no label
    confused: list[tuple[Box, Box]] = field(default_factory=list)  # found, but as another class


def match(labels: list[Box], predictions: list[Box], threshold: float = 0.5) -> Match:
    """Greedy matching, highest score first, at IoU >= ``threshold``.

    A prediction that overlaps a label of another class counts as ``confused``:
    the vehicle was found but put in the wrong class (for example a bus counted
    as a car).
    """
    result = Match()
    free = list(range(len(labels)))
    for pred in sorted(predictions, key=lambda p: -p.score):
        best, best_iou = None, threshold
        for i in free:
            if labels[i].cls == pred.cls and (overlap := iou(labels[i], pred)) >= best_iou:
                best, best_iou = i, overlap
        if best is not None:
            result.hits.append((labels[best], pred))
            free.remove(best)
            continue
        other = [i for i in free if iou(labels[i], pred) >= threshold]
        if other:
            i = max(other, key=lambda j: iou(labels[j], pred))
            result.confused.append((labels[i], pred))
            free.remove(i)
        else:
            result.false.append(pred)
    result.missed = [labels[i] for i in free]
    return result


def predict_tiles(
    model, tiles: list[np.ndarray], thresholds: dict[str, float] | None = None
) -> list[list[Box]]:
    """Run the model on tiles exactly as the detector does (same size, classes and thresholds)."""
    thresholds = thresholds or DEFAULT_CLASS_CONFIDENCE
    mapping = class_mapping(model.names)
    results = model.predict(tiles, imgsz=640, conf=min(thresholds.values()), device="cpu", verbose=False)
    out = []
    for result in results:
        boxes = []
        for (x1, y1, x2, y2), score, cls in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.int().tolist(),
            strict=True,
        ):
            project = mapping.get(cls)
            if project is not None and score >= thresholds[CLASS_NAMES[project]]:
                boxes.append(Box(CLASS_NAMES[project], x1, y1, x2, y2, score))
        out.append(boxes)
    return out


@dataclass
class Tally:
    """Hits, misses and confusions of one group of labelled vehicles."""

    labels: int = 0
    hits: int = 0
    confused: int = 0

    @property
    def recall(self) -> float | None:
        """Share of the group's vehicles found in the right class."""
        return self.hits / self.labels if self.labels else None


def group_recall(matches: Iterable[tuple[str, Match]], key) -> dict[str, Tally]:
    """Recall of every group of labels; ``key(tile_name, label_box)`` names the group."""
    tallies: dict[str, Tally] = {}
    for tile, m in matches:
        for label, _ in m.hits:
            t = tallies.setdefault(key(tile, label), Tally())
            t.labels += 1
            t.hits += 1
        for label, _ in m.confused:
            t = tallies.setdefault(key(tile, label), Tally())
            t.labels += 1
            t.confused += 1
        for label in m.missed:
            tallies.setdefault(key(tile, label), Tally()).labels += 1
    return tallies


def precision_by_class(matches: Iterable[tuple[str, Match]]) -> dict[str, tuple[int, int]]:
    """For each predicted class: (correct predictions, all predictions)."""
    counts: dict[str, list[int]] = {}
    for _, m in matches:
        for _, pred in m.hits:
            c = counts.setdefault(pred.cls, [0, 0])
            c[0] += 1
            c[1] += 1
        for pred in m.false:
            counts.setdefault(pred.cls, [0, 0])[1] += 1
        for _, pred in m.confused:
            counts.setdefault(pred.cls, [0, 0])[1] += 1
    return {cls: (good, total) for cls, (good, total) in counts.items()}


def in_zone(tile_name: str, box: Box) -> bool:
    """Whether the box centre lies in the counting zone, like the vehicles the service counts."""
    position = tile_name.rsplit("_", 1)[-1]
    row, col = int(position[1]), int(position[3])
    x = TILE_ORIGIN[0] + col * TILE_SIZE[0] + (box.x1 + box.x2) / 2 / TILE_SCALE
    y = TILE_ORIGIN[1] + row * TILE_SIZE[1] + (box.y1 + box.y2) / 2 / TILE_SCALE
    return bool(_ZONE.contains_point((x, y)))


_ZONE = PolygonPath(ROI_POLYGON)


def evaluate_tiles(model, data_dir: Path, zone_only: bool = True) -> dict:
    """Match the model against every labelled tile under ``data_dir/{train,val}``.

    With ``zone_only`` (the default) labels and predictions outside the counting
    zone are left out, as they never reach the counts. Returns the matches with
    the split and name of each tile; the name ends in ``r<row>c<col>``, and row 0
    is the far side of the junction.
    """
    tiles = []
    for split in ("train", "val"):
        for image_path in sorted((data_dir / split / "images").glob("*.jpg")):
            label_path = data_dir / split / "labels" / f"{image_path.stem}.txt"
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            tiles.append((split, image_path.stem, image, load_labels(label_path, width, height)))
    predictions = predict_tiles(model, [t[2] for t in tiles])
    if zone_only:
        tiles = [(s, n, img, [b for b in labels if in_zone(n, b)]) for s, n, img, labels in tiles]
        predictions = [
            [b for b in preds if in_zone(t[1], b)] for t, preds in zip(tiles, predictions, strict=True)
        ]
    return {
        "tiles": [(split, name) for split, name, _, _ in tiles],
        "matches": [
            match(labels, preds) for (_, _, _, labels), preds in zip(tiles, predictions, strict=True)
        ],
    }


def position_of(tile_name: str) -> str:
    """'far side' for the top row of tiles, 'near side' for the bottom row."""
    return "far side" if tile_name.rsplit("_", 1)[-1].startswith("r0") else "near side"
