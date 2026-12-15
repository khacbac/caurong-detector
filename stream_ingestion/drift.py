"""Image-level drift features for the camera frames.

The model was trained and checked on daytime frames from one afternoon. When the
picture changes (night, rain, glare, a dirty or moved lens) its counts become
unreliable long before anyone notices in the numbers. Three cheap features of
each sampled frame catch most of these changes:

* ``brightness``: mean grey level (night, over-exposure);
* ``contrast``: standard deviation of grey levels (fog, rain, glare);
* ``sharpness``: variance of the Laplacian (blur, a dirty lens, lost focus).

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

FEATURES = ("brightness", "contrast", "sharpness")
#: Frames are shrunk to this size first, so the features do not depend on the stream's resolution.
FEATURE_SIZE = (320, 180)
#: Lower bounds for the reference spread, so a reference from a few similar frames is not oversensitive.
MIN_STD = {"brightness": 4.0, "contrast": 3.0, "sharpness_ratio": 0.15}


def image_features(frame: np.ndarray) -> dict[str, float]:
    """Brightness, contrast and sharpness of a BGR frame."""
    small = cv2.resize(frame, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return {
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
    }


@dataclass
class DriftReference:
    """Mean and spread of each feature over the reference frames."""

    mean: dict[str, float]
    std: dict[str, float]
    frames: int = 0
    source: str = ""

    @classmethod
    def from_features(cls, rows: list[dict[str, float]], source: str = "") -> DriftReference:
        """Summarise the features of the reference frames."""
        if not rows:
            raise ValueError("a drift reference needs at least one frame")
        mean = {f: float(np.mean([r[f] for r in rows])) for f in FEATURES}
        std = {f: float(np.std([r[f] for r in rows])) for f in FEATURES}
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
        if feature == "sharpness":
            floor = MIN_STD["sharpness_ratio"] * self.mean[feature]
        else:
            floor = MIN_STD[feature]
        return max(self.std[feature], floor)

    def zscores(self, features: dict[str, float]) -> dict[str, float]:
        """Distance of each feature from the reference mean, in reference standard deviations."""
        return {f: (features[f] - self.mean[f]) / self.spread(f) for f in FEATURES}
