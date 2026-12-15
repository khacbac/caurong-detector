"""Tests for the training pipeline: data checks, class mapping, overrides, gate and the MLflow model."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from inference_service.detector import VISDRONE_TO_PROJECT, class_mapping
from pipeline import gate
from pipeline.data_checks import validate
from pipeline.run import _metric_name, apply_overrides

ROOT = Path(__file__).resolve().parent.parent
RULES = {
    "max_abs_count_error": 0.15,
    "min_motorbike_r": 0.85,
    "min_far_side_motorbike_recall": 0.75,
    "max_int8_count_shift": 0.05,
    "max_motorbike_mae_regression": 1.0,
}
GOOD = {
    "car_count_error": 0.08,
    "motorbike_count_error": -0.07,
    "motorbike_r": 0.92,
    "motorbike_recall_far": 0.79,
    "motorbike_mae": 10.7,
    "int8_car_count_error": 0.09,
    "int8_motorbike_count_error": -0.07,
}


# --- data checks ---------------------------------------------------------------------------


def test_the_dataset_passes_and_warns_about_rare_classes():
    """The committed data has no errors; buses and trucks are flagged as too rare to learn."""
    report = validate(ROOT / "data")
    assert report.ok, report.errors
    assert report.images == {"train": 24, "val": 6} and report.eval_frames == 9
    assert any("'bus'" in w for w in report.warnings) and any("'truck'" in w for w in report.warnings)
    assert report.fingerprint == validate(ROOT / "data").fingerprint


@pytest.fixture
def broken_data(tmp_path: Path) -> Path:
    """Copy the dataset and plant one fault of each kind the checks look for."""
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data", data)
    train_labels = sorted((data / "train" / "labels").glob("*.txt"))
    train_labels[0].write_text("12 0.5 0.5 0.1 0.1\n")  # unknown class
    train_labels[1].write_text("9 0.98 0.5 0.2 0.1\n")  # box leaves the image
    sorted((data / "train" / "images").glob("*.jpg"))[2].unlink()  # label without image
    leaked = sorted((data / "train" / "images").glob("*.jpg"))[3]
    shutil.copy(leaked, data / "val" / "images" / "leak.jpg")  # same picture in train and val
    shutil.copy(sorted((data / "train" / "labels").glob("*.txt"))[3], data / "val" / "labels" / "leak.txt")
    counts = (data / "eval" / "manual_counts.csv").read_text().replace("01_0003,14,11", "01_0003,14,-1")
    (data / "eval" / "manual_counts.csv").write_text(counts)
    return data


def test_each_kind_of_fault_is_an_error(broken_data):
    """Unknown class, box outside the image, missing image, leakage and a bad hand count all fail."""
    report = validate(broken_data)
    text = "\n".join(report.errors)
    assert not report.ok
    assert "class 12 outside" in text
    assert "leaves the image" in text
    assert "no image" in text
    assert "same image as" in text
    assert "not a whole number" in text
    assert report.fingerprint != validate(ROOT / "data").fingerprint


# --- class mapping -------------------------------------------------------------------------


def test_class_mapping_by_name_matches_the_visdrone_table():
    """Mapping VisDrone's names gives the fixed table the project started with."""
    names = {
        0: "pedestrian",
        1: "people",
        2: "bicycle",
        3: "car",
        4: "van",
        5: "truck",
        6: "tricycle",
        7: "awning-tricycle",
        8: "bus",
        9: "motor",
    }
    assert class_mapping(names) == VISDRONE_TO_PROJECT


def test_class_mapping_accepts_a_four_class_head_and_rejects_a_head_without_vehicles():
    """A head trained on the project classes maps one to one; a head with no vehicle class fails."""
    assert class_mapping({0: "car", 1: "motorbike", 2: "bus", 3: "truck"}) == {0: 0, 1: 1, 2: 2, 3: 3}
    with pytest.raises(ValueError):
        class_mapping({0: "person", 1: "dog"})


# --- parameters ----------------------------------------------------------------------------


def test_overrides_change_one_value_and_reject_unknown_keys():
    """--set train.seed=1 changes the seed only; a key absent from params.yaml is refused."""
    params = {"train": {"seed": 0, "epochs": 60}}
    assert apply_overrides(params, ["train.seed=1"]) == {"train": {"seed": 1, "epochs": 60}}
    with pytest.raises(SystemExit):
        apply_overrides(params, ["train.sed=1"])


def test_metric_names_are_made_safe_for_mlflow():
    """Ultralytics column names with brackets become valid MLflow metric names."""
    assert _metric_name("metrics/mAP50(B)") == "metrics/mAP50B"


# --- gate ----------------------------------------------------------------------------------


def test_a_good_candidate_passes_without_a_champion():
    """All rules hold; the missing champion is noted, not failed."""
    result = gate.check(GOOD, RULES)
    assert result.passed and not result.reasons
    assert any("no champion" in n for n in result.notes)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"motorbike_count_error": -0.30}, "motorbike count error"),
        ({"car_count_error": 0.20}, "car count error"),
        ({"motorbike_r": 0.70}, "motorbike correlation"),
        ({"motorbike_recall_far": 0.60}, "far-side motorbike recall"),
        ({"int8_motorbike_count_error": 0.05}, "INT8 export moves the motorbike total"),
    ],
)
def test_each_rule_can_reject_a_candidate(change, reason):
    """Breaking one rule fails the gate and names that rule."""
    result = gate.check(GOOD | change, RULES)
    assert not result.passed
    assert any(reason in r for r in result.reasons)


def test_a_candidate_clearly_worse_than_the_champion_is_rejected():
    """A motorbike MAE more than 1 vehicle per frame above the champion's fails; a small one passes."""
    assert not gate.check(GOOD | {"motorbike_mae": 12.0}, RULES, champion={"motorbike_mae": 10.7}).passed
    assert gate.check(GOOD | {"motorbike_mae": 11.2}, RULES, champion={"motorbike_mae": 10.7}).passed


def test_a_run_without_int8_export_is_noted():
    """Skipping the export is allowed, but the gate says quantisation was not checked."""
    candidate = {k: v for k, v in GOOD.items() if not k.startswith("int8_")}
    result = gate.check(candidate, RULES)
    assert result.passed and any("INT8" in n for n in result.notes)


# --- the MLflow model ----------------------------------------------------------------------


def test_pyfunc_model_counts_vehicles_per_jpeg():
    """The registered model takes a column of JPEG bytes and returns one row of counts per frame."""
    from pipeline.mlflow_model import COUNT_COLUMNS, VehicleCounter

    model = VehicleCounter()
    context = SimpleNamespace(
        artifacts={"weights": str(ROOT / "models" / "best.pt")},
        model_config={"class_confidence": {"car": 0.45, "motorbike": 0.25, "bus": 0.25, "truck": 0.25}},
    )
    model.load_context(context)
    jpegs = [
        (ROOT / "tests" / "assets" / name).read_bytes()
        for name in ("frame_03_quiet.jpg", "frame_17_busy.jpg")
    ]
    counts = model.predict(context, pd.DataFrame({"image": jpegs}))
    assert list(counts.columns) == list(COUNT_COLUMNS)
    assert len(counts) == 2
    assert (counts >= 0).all().all()
    assert counts.loc[1, "motorbike"] > counts.loc[0, "motorbike"]  # the busy frame has more motorbikes
