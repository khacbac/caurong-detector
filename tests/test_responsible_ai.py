"""Tests for the Responsible AI checks: box matching, groups, robustness conditions, EigenCAM, privacy."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from responsible_ai import fairness as fair
from responsible_ai.robustness import CONDITIONS
from stream_ingestion.ingest_batched import CSV_FIELDS

ROOT = Path(__file__).resolve().parent.parent
TILE = ROOT / "data" / "val" / "images" / "t09_0054_r0c1.jpg"


def _box(cls: str, x: float, y: float, size: float = 20.0, score: float = 0.9) -> fair.Box:
    return fair.Box(cls, x, y, x + size, y + size, score)


# --- fairness ------------------------------------------------------------------------------


def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    """IoU is 1 for the same box, 0 for disjoint boxes and 1/3 for a half shift."""
    a = _box("car", 0, 0)
    assert fair.iou(a, a) == pytest.approx(1.0)
    assert fair.iou(a, _box("car", 100, 100)) == 0.0
    assert fair.iou(a, _box("car", 10, 0)) == pytest.approx(1 / 3)


def test_match_sorts_hits_misses_false_alarms_and_class_confusions():
    """Each label ends in exactly one bucket, and a vehicle found as another class is a confusion."""
    labels = [_box("car", 0, 0), _box("motorbike", 100, 0), _box("truck", 200, 0)]
    predictions = [
        _box("car", 1, 1, score=0.9),  # hit
        _box("car", 201, 0, score=0.8),  # truck found as a car
        _box("motorbike", 300, 300, score=0.7),  # nothing there
    ]
    m = fair.match(labels, predictions)
    assert [(lab.cls, p.cls) for lab, p in m.hits] == [("car", "car")]
    assert [(lab.cls, p.cls) for lab, p in m.confused] == [("truck", "car")]
    assert [lab.cls for lab in m.missed] == ["motorbike"]
    assert [p.cls for p in m.false] == ["motorbike"]


def test_one_prediction_cannot_match_two_labels():
    """Two labels on top of each other need two predictions; the second label is a miss."""
    labels = [_box("motorbike", 0, 0), _box("motorbike", 1, 1)]
    m = fair.match(labels, [_box("motorbike", 0, 0)])
    assert len(m.hits) == 1 and len(m.missed) == 1


def test_group_recall_and_precision_count_every_box_once():
    """Recall counts hits over labels per group; precision counts confusions as wrong predictions."""
    labels = [_box("car", 0, 0), _box("car", 100, 0), _box("truck", 200, 0)]
    m = fair.match(labels, [_box("car", 0, 0), _box("car", 200, 0)])
    tallies = fair.group_recall([("t_r0c0", m)], lambda tile, box: box.cls)
    assert (tallies["car"].labels, tallies["car"].hits) == (2, 1)
    assert tallies["car"].recall == 0.5
    assert (tallies["truck"].labels, tallies["truck"].confused) == (1, 1)
    assert fair.precision_by_class([("t_r0c0", m)]) == {"car": (1, 2)}


def test_size_groups_use_reference_frame_pixels():
    """A 20 px box on a 2x tile is a 10 px vehicle on the frame."""
    assert fair.Box("motorbike", 0, 0, 20, 12).frame_size == 10.0
    assert fair.size_bucket(9.9) == "< 10 px"
    assert fair.size_bucket(10.0) == "10-14 px"
    assert fair.size_bucket(50.0) == ">= 20 px"


def test_tile_side_and_counting_zone():
    """Row 0 tiles are the far side; a box is kept only when its centre is in the zone."""
    assert fair.position_of("t09_0054_r0c1") == "far side"
    assert fair.position_of("t11_0106_r1c1") == "near side"
    # Tile r1c0 starts at (250, 335) on the frame; (420, 450) is inside the zone, (255, 340) is not.
    inside = fair.Box("car", 2 * 170 - 5, 2 * 115 - 5, 2 * 170 + 5, 2 * 115 + 5)
    outside = fair.Box("car", 0, 0, 10, 10)
    assert fair.in_zone("x_r1c0", inside)
    assert not fair.in_zone("x_r1c0", outside)


def test_labels_keep_only_vehicle_classes(tmp_path):
    """VisDrone people and bicycles are dropped; vans become cars."""
    path = tmp_path / "t.txt"
    path.write_text("0 0.5 0.5 0.1 0.1\n4 0.5 0.5 0.2 0.2\n9 0.25 0.25 0.1 0.1\n2 0.1 0.1 0.1 0.1\n")
    boxes = fair.load_labels(path, 100, 100)
    assert [b.cls for b in boxes] == ["car", "motorbike"]
    assert boxes[0].x1 == pytest.approx(40.0) and boxes[0].x2 == pytest.approx(60.0)


# --- robustness ----------------------------------------------------------------------------


def test_conditions_keep_the_frame_shape_and_type_and_start_with_the_original():
    """Every degradation returns an image the detector accepts; the first condition is no change."""
    frame = cv2.imread(str(ROOT / "tests" / "assets" / "frame_03_quiet.jpg"))
    assert CONDITIONS[0][0] == "original"
    assert np.array_equal(CONDITIONS[0][2](frame), frame)
    for _, name, transform in CONDITIONS:
        out = transform(frame)
        assert out.shape == frame.shape and out.dtype == np.uint8, name


def test_darkening_and_noise_go_the_expected_way():
    """'darker' lowers the mean grey level; 'noise' raises the pixel spread on a flat image."""
    flat = np.full((100, 100, 3), 128, np.uint8)
    darker = dict((name, fn) for _, name, fn in CONDITIONS)["darker -60"](flat)
    noisy = dict((name, fn) for _, name, fn in CONDITIONS)["noise sd 25"](flat)
    assert darker.mean() == pytest.approx(68, abs=1)
    assert noisy.std() > 20


# --- explanations --------------------------------------------------------------------------


def test_eigencam_map_matches_the_tile_and_lights_up_vehicles():
    """The map has the tile's size and values in [0, 1], and is brighter on vehicles than around them."""
    from ultralytics import YOLO

    from responsible_ai.explain import eigencam, overlay

    tile = cv2.imread(str(TILE))
    cam = eigencam(YOLO(str(ROOT / "models" / "best.pt")), tile)
    assert cam.shape == tile.shape[:2]
    assert 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-6
    height, width = tile.shape[:2]
    labels = fair.load_labels(ROOT / "data" / "val" / "labels" / "t09_0054_r0c1.txt", width, height)
    mask = np.zeros(cam.shape, bool)
    for b in labels:
        mask[int(b.y1) : int(b.y2), int(b.x1) : int(b.x2)] = True
    assert cam[mask].mean() > 1.5 * cam[~mask].mean()
    assert overlay(tile, cam).shape == tile.shape


# --- privacy -------------------------------------------------------------------------------


def test_services_never_write_images():
    """Frames live only in memory: no service code saves a picture to disk."""
    pattern = re.compile(r"imwrite|\.save\(|write_bytes|open\([^)]*['\"]wb")
    offenders = [
        f"{path.relative_to(ROOT)}:{n}"
        for folder in ("inference_service", "stream_ingestion")
        for path in sorted((ROOT / folder).glob("*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line) and not line.lstrip().startswith("#")
    ]
    assert not offenders, f"image writes in services: {offenders}"


def test_ingestion_output_holds_counts_not_pictures_or_boxes():
    """The CSV the ingestion keeps has counts and timings only: no image, no box, no track id."""
    assert set(CSV_FIELDS) == {
        "captured_at",
        "camera_id",
        "frame_id",
        "car",
        "motorbike",
        "bus",
        "truck",
        "detections",
        "batch_size",
        "queue_wait_ms",
        "batch_round_trip_ms",
        "error",
    }
