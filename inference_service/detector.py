"""YOLO26 loading and inference for the Tây Cầu Rồng camera.

Vehicles near the elevated camera are only 6-10 px wide in a full frame, so the
detector does not run the model on the whole frame. It resizes the frame to the
reference size (1290x725), cuts the area around the counting zone into 2x2 tiles
of 240x250 px, upscales each tile 2x and runs the four tiles as one batch. Boxes
are mapped back to the frame, de-duplicated with NMS across tiles, converted to
the project's 4 classes and flagged when their centre lies inside the zone.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from matplotlib.path import Path as PolygonPath
from ultralytics import YOLO

#: Size the counting zone and the tiles are defined on.
REF_SIZE: tuple[int, int] = (1290, 725)

#: Counting zone (region of interest) on the reference frame, clockwise.
ROI_POLYGON: list[tuple[int, int]] = [
    (535, 95),
    (700, 95),
    (700, 175),
    (650, 230),
    (635, 300),
    (620, 420),
    (650, 490),
    (690, 520),
    (690, 575),
    (300, 575),
    (265, 470),
    (300, 390),
    (380, 330),
    (450, 250),
    (515, 160),
]

#: Top-left corner and size of each of the 2x2 tiles on the reference frame.
TILE_ORIGIN: tuple[int, int] = (250, 85)
TILE_SIZE: tuple[int, int] = (240, 250)
TILE_SCALE: int = 2

#: The project's classes, in the order of their ids.
CLASS_NAMES: tuple[str, ...] = ("car", "motorbike", "bus", "truck")

#: VisDrone class id -> project class id (van counts as car; people classes are dropped).
VISDRONE_TO_PROJECT: dict[int, int] = {3: 0, 4: 0, 9: 1, 8: 2, 5: 3}

#: Model class name -> project class name. Any model whose classes carry these names can be
#: plugged in (VisDrone-style heads, or a head trained directly on the 4 project classes).
NAME_TO_PROJECT: dict[str, str] = {
    "car": "car",
    "van": "car",
    "motor": "motorbike",
    "motorbike": "motorbike",
    "motorcycle": "motorbike",
    "bus": "bus",
    "truck": "truck",
}


def class_mapping(names: dict[int, str]) -> dict[int, int]:
    """Map a model's class ids to project class ids by class name; other classes are dropped."""
    mapping = {}
    for class_id, name in names.items():
        project = NAME_TO_PROJECT.get(str(name).lower())
        if project is not None:
            mapping[int(class_id)] = CLASS_NAMES.index(project)
    if not mapping:
        raise ValueError(f"the model has none of the vehicle classes {sorted(NAME_TO_PROJECT)}: {names}")
    return mapping


#: Default per-class score thresholds, tuned on 9 hand-counted frames: a higher bar for
#: cars removes most double counts, while motorbikes need a low bar to be found at all.
DEFAULT_CLASS_CONFIDENCE: dict[str, float] = {"car": 0.45, "motorbike": 0.25, "bus": 0.25, "truck": 0.25}

MIN_IMAGE_SIDE = 64


class InvalidImageError(ValueError):
    """Raised when the bytes do not decode to a usable image."""


@dataclass(frozen=True)
class Detection:
    """One vehicle found in a frame, in the frame's own pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    in_roi: bool


@dataclass
class DetectionResult:
    """All detections of one frame plus the per-class count inside the zone."""

    detections: list[Detection]
    width: int
    height: int
    inference_ms: float
    roi_counts: dict[str, int] = field(default_factory=dict)


def parse_class_confidence(spec: str) -> dict[str, float]:
    """Parse ``"car=0.45,motorbike=0.25"`` into a per-class threshold mapping.

    Raises:
        ValueError: on an unknown class name or a threshold outside [0, 1).
    """
    thresholds: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        name, _, value = item.partition("=")
        name = name.strip()
        if name not in CLASS_NAMES:
            raise ValueError(f"unknown class in thresholds: {name!r}")
        threshold = float(value)
        if not 0.0 <= threshold < 1.0:
            raise ValueError(f"threshold for {name} must be in [0, 1): {threshold}")
        thresholds[name] = threshold
    return thresholds


def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR image.

    Raises:
        InvalidImageError: if the payload is empty, corrupted or too small.
    """
    if not data:
        raise InvalidImageError("empty image payload")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("payload is not a decodable image")
    height, width = image.shape[:2]
    if min(height, width) < MIN_IMAGE_SIDE:
        raise InvalidImageError(f"image too small: {width}x{height}, minimum side {MIN_IMAGE_SIDE}px")
    return image


class VehicleDetector:
    """Wraps a fine-tuned YOLO26 model with the tiling used for this camera."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        device: str = "cpu",
        class_confidence: dict[str, float] | None = None,
        nms_iou: float = 0.5,
    ) -> None:
        """Load the weights once; the model is reused for every request.

        Args:
            model_path: fine-tuned YOLO26 weights (``.pt``), or an exported model
                (``.onnx``, ``.engine`` or an ``*_openvino_model`` folder).
            device: ``cpu`` or a CUDA index such as ``0``.
            class_confidence: score threshold per project class; missing classes use
                :data:`DEFAULT_CLASS_CONFIDENCE`.
            nms_iou: IoU above which overlapping boxes from neighbouring tiles are merged.
        """
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"model weights not found: {self.model_path}")
        self.device = device
        self.class_confidence = {**DEFAULT_CLASS_CONFIDENCE, **(class_confidence or {})}
        self.nms_iou = nms_iou
        self.model = YOLO(self.model_path)
        self.class_map = class_mapping(self.model.names)
        self._roi = PolygonPath(ROI_POLYGON)
        # One warm-up pass so that the first real request is not slowed by lazy initialisation.
        blank = np.zeros((REF_SIZE[1], REF_SIZE[0], 3), dtype=np.uint8)
        self.detect(blank)

    def _tiles(self, frame: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        """Cut the reference frame into upscaled tiles around the counting zone."""
        x0, y0 = TILE_ORIGIN
        tw, th = TILE_SIZE
        tiles = []
        for y in (y0, y0 + th):
            for x in (x0, x0 + tw):
                crop = frame[y : y + th, x : x + tw]
                tiles.append(
                    (
                        x,
                        y,
                        cv2.resize(crop, (tw * TILE_SCALE, th * TILE_SCALE), interpolation=cv2.INTER_CUBIC),
                    )
                )
        return tiles

    def detect(self, image: np.ndarray, confidence: float | None = None) -> DetectionResult:
        """Detect vehicles in one BGR image of any size.

        Args:
            image: BGR frame, as returned by OpenCV.
            confidence: one threshold for every class, overriding the per-class defaults;
                ``None`` or 0 keeps the per-class thresholds.

        Returns:
            Detections in the input image's coordinates and the counts inside the zone.
        """
        return self.detect_many([image], confidence)[0]

    def _thresholds(self, confidence: float | None) -> dict[str, float]:
        """Per-class thresholds for one call: the override if given, else the defaults."""
        if confidence and confidence > 0:
            return dict.fromkeys(CLASS_NAMES, confidence)
        return self.class_confidence

    def detect_many(self, images: list[np.ndarray], confidence: float | None = None) -> list[DetectionResult]:
        """Detect vehicles in several frames with a single model call.

        All tiles of all frames (4 per frame) go through the model as one batch, which
        amortises the per-call overhead; ``inference_ms`` of each result is the batch
        time divided by the number of frames.
        """
        thresholds = self._thresholds(confidence)
        prepared = []
        for image in images:
            height, width = image.shape[:2]
            frame = cv2.resize(image, REF_SIZE, interpolation=cv2.INTER_AREA)
            prepared.append((width, height, self._tiles(frame)))

        start = time.perf_counter()
        batch = [tile for _, _, tiles in prepared for _, _, tile in tiles]
        results = self.model.predict(
            batch, imgsz=640, conf=min(thresholds.values()), device=self.device, verbose=False
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        outputs = []
        for index, (width, height, tiles) in enumerate(prepared):
            per_frame = results[index * len(tiles) : (index + 1) * len(tiles)]
            outputs.append(
                self._postprocess(tiles, per_frame, thresholds, width, height, elapsed_ms / len(images))
            )
        return outputs

    def _postprocess(
        self,
        tiles: list[tuple[int, int, np.ndarray]],
        results: list,
        thresholds: dict[str, float],
        width: int,
        height: int,
        inference_ms: float,
    ) -> DetectionResult:
        """Map tile boxes back to the frame, merge duplicates, map classes, flag the zone."""
        sx, sy = width / REF_SIZE[0], height / REF_SIZE[1]
        rows = []
        for (x, y, _), result in zip(tiles, results, strict=True):
            boxes = result.boxes
            for (x1, y1, x2, y2), score, cls in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), strict=True
            ):
                project_cls = self.class_map.get(cls)
                if project_cls is not None and score >= thresholds[CLASS_NAMES[project_cls]]:
                    rows.append(
                        [
                            x1 / TILE_SCALE + x,
                            y1 / TILE_SCALE + y,
                            x2 / TILE_SCALE + x,
                            y2 / TILE_SCALE + y,
                            score,
                            project_cls,
                        ]
                    )
        if rows:
            stacked = torch.tensor(rows)
            keep = torchvision.ops.batched_nms(
                stacked[:, :4], stacked[:, 4], stacked[:, 5].long(), self.nms_iou
            )
            rows = stacked[keep].tolist()

        detections = []
        counts = dict.fromkeys(CLASS_NAMES, 0)
        for x1, y1, x2, y2, score, cls in rows:
            class_id = int(cls)
            inside = bool(self._roi.contains_point(((x1 + x2) / 2, (y1 + y2) / 2)))
            if inside:
                counts[CLASS_NAMES[class_id]] += 1
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=CLASS_NAMES[class_id],
                    confidence=float(score),
                    box=(x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                    in_roi=inside,
                )
            )
        return DetectionResult(
            detections=detections, width=width, height=height, inference_ms=inference_ms, roi_counts=counts
        )
