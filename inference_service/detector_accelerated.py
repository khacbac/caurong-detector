"""Accelerated, batched vehicle detector (Lab 2).

Finds the compiled models produced by ``export_accelerated.py`` and loads the
fastest one this machine can run, falling back to the PyTorch weights. The
order comes from the benchmark in ``runs/benchmark/`` (see README):

1. ``tensorrt_fp16``  – only when a CUDA GPU is present
2. ``openvino_int8``  – fastest on CPUs with AVX-512 VNNI / AMX
3. ``openvino_fp16``
4. ``openvino_fp32``
5. ``onnx_fp32``      – ONNX Runtime
6. ``onnx_fp16``      – ONNX Runtime (FP16 is emulated on most CPUs, so it ranks last)
7. ``pytorch``        – ``models/best.pt``

Set ``ENGINE`` to one of these names to force a runtime instead of ``auto``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from inference_service.detector import DetectionResult, VehicleDetector

LOG = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
ACCELERATED_DIR = ROOT / "models" / "accelerated"


@dataclass(frozen=True)
class EngineSpec:
    """One compiled model the detector can load."""

    name: str
    path: Path
    needs_cuda: bool = False

    def available(self) -> bool:
        """Return True when the file exists and the hardware it needs is present."""
        return self.path.exists() and (not self.needs_cuda or torch.cuda.is_available())


def engine_candidates(root: Path = ACCELERATED_DIR, pytorch_weights: Path | None = None) -> list[EngineSpec]:
    """List every runtime in priority order, available or not."""
    return [
        EngineSpec("tensorrt_fp16", root / "tensorrt_fp16" / "best.engine", needs_cuda=True),
        EngineSpec("openvino_int8", root / "openvino_int8" / "best_int8_openvino_model"),
        EngineSpec("openvino_fp16", root / "openvino_fp16" / "best_openvino_model"),
        EngineSpec("openvino_fp32", root / "openvino_fp32" / "best_openvino_model"),
        EngineSpec("onnx_fp32", root / "onnx_fp32" / "best.onnx"),
        EngineSpec("onnx_fp16", root / "onnx_fp16" / "best.onnx"),
        EngineSpec("pytorch", pytorch_weights or ROOT / "models" / "best.pt"),
    ]


def select_engine(preferred: str = "auto", root: Path = ACCELERATED_DIR) -> EngineSpec:
    """Pick the runtime to load.

    Args:
        preferred: ``auto`` for the fastest available one, or a runtime name.
        root: folder holding the exported models.

    Raises:
        ValueError: if ``preferred`` is unknown.
        FileNotFoundError: if the requested runtime (or, for ``auto``, every runtime) is missing.
    """
    candidates = engine_candidates(root)
    if preferred != "auto":
        by_name = {spec.name: spec for spec in candidates}
        if preferred not in by_name:
            raise ValueError(f"unknown engine {preferred!r}; choose from {sorted(by_name)} or 'auto'")
        spec = by_name[preferred]
        if not spec.available():
            raise FileNotFoundError(f"engine {preferred} is not available: {spec.path}")
        return spec
    for spec in candidates:
        if spec.available():
            return spec
    raise FileNotFoundError(f"no model found under {root} nor models/best.pt")


class AcceleratedVehicleDetector(VehicleDetector):
    """:class:`VehicleDetector` on a compiled runtime, with a bounded batch size."""

    def __init__(
        self,
        engine: EngineSpec,
        class_confidence: dict[str, float] | None = None,
        max_batch_frames: int = 8,
    ) -> None:
        """Load the compiled model; GPU engines use device 0, everything else the CPU."""
        self.engine = engine
        self.max_batch_frames = max_batch_frames
        device = (
            "0"
            if engine.needs_cuda or (engine.name.startswith("onnx") and torch.cuda.is_available())
            else "cpu"
        )
        super().__init__(engine.path, device=device, class_confidence=class_confidence)
        LOG.info("loaded engine %s from %s on %s", engine.name, engine.path, device)

    def detect_batch(
        self, images: list[np.ndarray], confidence: float | None = None
    ) -> list[DetectionResult]:
        """Run up to ``max_batch_frames`` frames through the model in one call."""
        if not images:
            raise ValueError("empty batch")
        if len(images) > self.max_batch_frames:
            raise ValueError(f"batch of {len(images)} frames exceeds the limit of {self.max_batch_frames}")
        return self.detect_many(images, confidence)


def from_environment() -> AcceleratedVehicleDetector:
    """Build the detector from ``ENGINE``, ``MODELS_DIR`` and ``MAX_BATCH_FRAMES``."""
    from inference_service.detector import parse_class_confidence

    root = Path(os.getenv("MODELS_DIR", str(ACCELERATED_DIR)))
    engine = select_engine(os.getenv("ENGINE", "auto"), root)
    return AcceleratedVehicleDetector(
        engine,
        class_confidence=parse_class_confidence(os.getenv("CLASS_CONFIDENCE", "")),
        max_batch_frames=int(os.getenv("MAX_BATCH_FRAMES", "8")),
    )
