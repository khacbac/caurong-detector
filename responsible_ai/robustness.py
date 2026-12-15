"""Robustness: how much the counts move when the picture changes.

The model was only checked on daytime frames. This module degrades the 9
hand-counted frames the way the weather and the hardware would (dusk, glare,
fog, a dirty or shaking lens, sensor noise at night), counts them again and
records, for each condition, the counting error against the hand counts and how
far the frames drift from the reference (the z-score the monitoring alerts on).
It answers two questions: which conditions break the counter, and does the
``ImageDrift`` alert (|z| > 3) fire before the counts go wrong?
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from stream_ingestion.drift import DriftReference, image_features


def _shift(beta: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda img: cv2.convertScaleAbs(img, alpha=1.0, beta=beta)


def _fog(strength: float) -> Callable[[np.ndarray], np.ndarray]:
    def apply(img: np.ndarray) -> np.ndarray:
        haze = np.full_like(img, 200)
        return cv2.addWeighted(img, 1 - strength, haze, strength, 0)

    return apply


def _blur(kernel: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda img: cv2.GaussianBlur(img, (kernel, kernel), 0)


def _noise(sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    def apply(img: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(0)
        noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)

    return apply


def _dusk(beta: float, sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    dark, noisy = _shift(beta), _noise(sigma)
    return lambda img: noisy(dark(img))


#: Conditions to test: (group, name, transform). "original" is the untouched frame.
CONDITIONS: tuple[tuple[str, str, Callable[[np.ndarray], np.ndarray]], ...] = (
    ("original", "original", lambda img: img),
    ("darker", "darker -30", _shift(-30)),
    ("darker", "darker -60", _shift(-60)),
    ("darker", "darker -90", _shift(-90)),
    ("brighter", "brighter +30", _shift(30)),
    ("brighter", "brighter +60", _shift(60)),
    ("fog", "fog 30%", _fog(0.3)),
    ("fog", "fog 50%", _fog(0.5)),
    ("blur", "blur 5 px", _blur(5)),
    ("blur", "blur 9 px", _blur(9)),
    ("noise", "noise sd 10", _noise(10)),
    ("noise", "noise sd 25", _noise(25)),
    ("dusk", "dusk (-60, noise 15)", _dusk(-60, 15)),
)


@dataclass
class ConditionResult:
    """Counts and drift of the 9 frames under one condition."""

    group: str
    name: str
    car: int
    motorbike: int
    car_error: float  # relative to the hand counts
    motorbike_error: float
    max_abs_z: float  # mean over the frames of the largest |z| of the three features


def evaluate_conditions(
    detector,
    frames: list[np.ndarray],
    hand_counts: dict[str, int],
    reference: DriftReference,
    conditions=CONDITIONS,
) -> list[ConditionResult]:
    """Count every frame under every condition; errors are against the hand-counted totals."""
    results = []
    for group, name, transform in conditions:
        changed = [transform(frame) for frame in frames]
        counts = detector.detect_many(changed)
        car = sum(c.roi_counts["car"] for c in counts)
        motorbike = sum(c.roi_counts["motorbike"] for c in counts)
        drift = [max(abs(z) for z in reference.zscores(image_features(img)).values()) for img in changed]
        results.append(
            ConditionResult(
                group=group,
                name=name,
                car=car,
                motorbike=motorbike,
                car_error=car / hand_counts["car"] - 1,
                motorbike_error=motorbike / hand_counts["motorbike"] - 1,
                max_abs_z=float(np.mean(drift)),
            )
        )
    return results
