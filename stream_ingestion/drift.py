"""Image-level drift features for the camera frames.

The model was trained and checked on daytime frames from one afternoon. When the
picture changes (night, rain, glare, a dirty or moved lens) its counts become
unreliable long before anyone notices in the numbers. Three cheap features of
each sampled frame catch most of these changes:

* ``brightness``: mean grey level (night, over-exposure);
* ``contrast``: standard deviation of grey levels (fog, rain, glare);
* ``sharpness``: variance of the Laplacian over the counting area (blur, a dirty
  lens, lost focus);
* ``noise``: estimated sensor noise over the counting area (low light, a failing
  camera), with Immerkaer's fast method.

Brightness and contrast are measured on a small copy of the frame. Sharpness and
noise are measured on the counting area at the resolution the model sees: in a
shrunk copy, blur and noise are averaged away and the counts can collapse while
the features hardly move (``responsible_ai/robustness.py`` found this).

Each feature is compared with a reference built from the frames the model was
evaluated on (``scripts/build_drift_reference.py``) as a z-score: how many
reference standard deviations the frame is away from the reference mean.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FEATURES = ("brightness", "contrast", "sharpness", "noise")
#: Brightness and contrast are measured on a copy of this size.
FEATURE_SIZE = (320, 180)
#: The frame size and the area the model analyses (the 2x2 tiles around the counting zone).
REF_SIZE = (1290, 725)
DETAIL_AREA = (250, 85, 730, 585)  # x1, y1, x2, y2 on the reference frame
#: Blur and noise change these two by a factor, so they are compared on a log scale.
LOG_FEATURES = ("sharpness", "noise")
#: Lower bounds for the reference spread (in log units for LOG_FEATURES), so a reference
#: from a few similar frames is not oversensitive.
MIN_STD = {"brightness": 4.0, "contrast": 3.0, "sharpness": 0.15, "noise": 0.15}
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def estimate_noise(grey: np.ndarray) -> float:
    """Estimate the standard deviation of the sensor noise in grey levels (J. Immerkaer, 1996)."""
    height, width = grey.shape
    residual = cv2.filter2D(grey.astype(np.float32), -1, _NOISE_KERNEL)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(residual).sum() / (6 * (width - 2) * (height - 2)))


def image_features(frame: np.ndarray) -> dict[str, float]:
    """Brightness, contrast, sharpness and noise of a BGR frame of any size."""
    small = cv2.cvtColor(cv2.resize(frame, FEATURE_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if frame.shape[1::-1] != REF_SIZE:
        frame = cv2.resize(frame, REF_SIZE, interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = DETAIL_AREA
    detail = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return {
        "brightness": float(small.mean()),
        "contrast": float(small.std()),
        "sharpness": float(cv2.Laplacian(detail, cv2.CV_64F).var()),
        "noise": estimate_noise(detail),
    }


@dataclass
class DriftReference:
    """Mean and spread of each feature over the reference frames (log scale for LOG_FEATURES)."""

    mean: dict[str, float]
    std: dict[str, float]
    frames: int = 0
    source: str = ""

    @classmethod
    def from_features(cls, rows: list[dict[str, float]], source: str = "") -> DriftReference:
        """Summarise the features of the reference frames."""
        if not rows:
            raise ValueError("a drift reference needs at least one frame")
        values = {f: np.array([_scale(f, r[f]) for r in rows]) for f in FEATURES}
        mean = {f: float(v.mean()) for f, v in values.items()}
        std = {f: float(v.std()) for f, v in values.items()}
        return cls(mean=mean, std=std, frames=len(rows), source=source)

    @classmethod
    def load(cls, path: str | Path) -> DriftReference:
        """Read a reference written by :meth:`save`."""
        data = json.loads(Path(path).read_text())
        return cls(
            mean=data["mean"], std=data["std"], frames=data.get("frames", 0), source=data.get("source", "")
        )

    def save(self, path: str | Path) -> None:
        """Write the reference as JSON."""
        payload = {"frames": self.frames, "source": self.source, "mean": self.mean, "std": self.std}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    def spread(self, feature: str) -> float:
        """Return the reference standard deviation, never below the floor for that feature."""
        return max(self.std[feature], MIN_STD[feature])

    def zscores(self, features: dict[str, float]) -> dict[str, float]:
        """Distance of each feature from the reference mean, in reference standard deviations."""
        return {f: (_scale(f, features[f]) - self.mean[f]) / self.spread(f) for f in FEATURES}


def _scale(feature: str, value: float) -> float:
    """Return the value the reference statistics are kept in: natural log for LOG_FEATURES."""
    return float(np.log(max(value, 1e-6))) if feature in LOG_FEATURES else value
