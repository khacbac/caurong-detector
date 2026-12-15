"""Tests for the monitoring layer: metrics, image drift and the Prometheus/Grafana configuration."""

from __future__ import annotations

import json
import re
import socket
import threading
from concurrent import futures
from pathlib import Path

import cv2
import grpc
import numpy as np
import pytest
import yaml
from prometheus_client import REGISTRY
from prometheus_client.metrics import MetricWrapperBase

from inference_service import metrics as inference_metrics
from inference_service.detector import CLASS_NAMES, Detection, DetectionResult
from inference_service.detector_accelerated import EngineSpec
from inference_service.server_accelerated import AcceleratedServicer
from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion import metrics as ingestion_metrics
from stream_ingestion.drift import FEATURES, DriftReference, image_features
from stream_ingestion.ingest_batched import BatchConfig, BatchedIngestor, CameraReader, QueuedFrame, Stats

ROOT = Path(__file__).resolve().parent.parent
MONITORING = ROOT / "monitoring"
FRAME_PATH = ROOT / "tests" / "assets" / "frame_03_quiet.jpg"


def _value(name: str, labels: dict[str, str] | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# --- Image drift ---------------------------------------------------------------------------


def test_features_follow_the_picture():
    """Darkening lowers brightness, blurring lowers sharpness, sensor noise raises noise."""
    frame = cv2.imread(str(FRAME_PATH))
    base = image_features(frame)
    darker = image_features(cv2.convertScaleAbs(frame, alpha=1.0, beta=-80))
    blurred = image_features(cv2.GaussianBlur(frame, (15, 15), 0))
    noisy = image_features(
        np.clip(
            frame.astype(np.int16) + 20 * np.random.default_rng(1).standard_normal(frame.shape), 0, 255
        ).astype(np.uint8)
    )
    assert set(base) == set(FEATURES)
    assert darker["brightness"] < base["brightness"] - 50
    assert blurred["sharpness"] < base["sharpness"] / 3
    assert noisy["noise"] > 3 * base["noise"]


def test_reference_flags_dark_blurred_and_noisy_frames_but_not_a_normal_one():
    """A real daytime frame stays within 3 SD of the reference; dusk, blur and noise do not.

    Blur and sensor noise cut the motorbike count by over 40% in the robustness study, so the
    monitor must see them too, not only changes of light.
    """
    reference = DriftReference.load(MONITORING / "drift_reference.json")
    frame = cv2.imread(str(FRAME_PATH))
    normal = reference.zscores(image_features(frame))
    dark = reference.zscores(image_features(cv2.convertScaleAbs(frame, alpha=1.0, beta=-90)))
    blurred = reference.zscores(image_features(cv2.GaussianBlur(frame, (5, 5), 0)))
    noisy_pixels = frame.astype(np.float32) + np.random.default_rng(0).normal(0, 10, frame.shape)
    noisy = reference.zscores(image_features(np.clip(noisy_pixels, 0, 255).astype(np.uint8)))
    assert all(abs(z) < 3 for z in normal.values())
    assert dark["brightness"] < -3
    assert blurred["sharpness"] < -3
    assert noisy["noise"] > 3


def test_reference_round_trip_and_spread_floor(tmp_path):
    """A saved reference loads back unchanged, and a zero spread is raised to the floor."""
    rows = [{"brightness": 100.0, "contrast": 50.0, "sharpness": 1000.0, "noise": 1.0}] * 3
    reference = DriftReference.from_features(rows, source="test")
    path = tmp_path / "ref.json"
    reference.save(path)
    loaded = DriftReference.load(path)
    assert loaded.mean == reference.mean and loaded.frames == 3
    assert loaded.spread("brightness") == 4.0
    # Sharpness and noise are kept on a log scale: halving the sharpness is log(2) / 0.15 SD away.
    assert loaded.mean["sharpness"] == pytest.approx(np.log(1000.0))
    halved = dict(rows[0], sharpness=500.0)
    assert loaded.zscores(halved)["sharpness"] == pytest.approx(-np.log(2) / 0.15)
    with pytest.raises(ValueError):
        DriftReference.from_features([])


def test_committed_reference_covers_the_reference_frames():
    """monitoring/drift_reference.json is built from the 44 reference frames."""
    data = json.loads((MONITORING / "drift_reference.json").read_text())
    assert data["frames"] == 44
    assert set(data["mean"]) == set(FEATURES)


# --- Inference service metrics -------------------------------------------------------------


class FakeAcceleratedDetector:
    """Answers DetectBatch with two counted detections per frame."""

    engine = EngineSpec("fake_engine", Path("fake.xml"))
    device = "cpu"
    max_batch_frames = 4

    def detect_batch(self, images, confidence=None):
        """Return one car and one motorbike in the zone for every image."""
        detections = [
            Detection(0, "car", 0.9, (0, 0, 10, 10), True),
            Detection(1, "motorbike", 0.6, (0, 0, 5, 5), True),
            Detection(1, "motorbike", 0.3, (0, 0, 5, 5), False),
        ]
        counts = dict.fromkeys(CLASS_NAMES, 0) | {"car": 1, "motorbike": 1}
        return [DetectionResult(detections, img.shape[1], img.shape[0], 1.0, counts) for img in images]


@pytest.fixture
def batch_stub():
    """Serve the fake accelerated detector over real gRPC and yield a stub."""
    port = _free_port()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    detector_pb2_grpc.add_VehicleDetectorServicer_to_server(
        AcceleratedServicer(FakeAcceleratedDetector()), server
    )
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield detector_pb2_grpc.VehicleDetectorStub(channel)
    server.stop(grace=None)


def test_detect_batch_is_counted_by_status_and_confidence(batch_stub):
    """Calls are counted by status code; only detections in the zone feed the confidence histogram."""
    jpeg = FRAME_PATH.read_bytes()
    ok_before = _value("caurong_inference_requests_total", {"method": "DetectBatch", "code": "OK"})
    bad_before = _value(
        "caurong_inference_requests_total", {"method": "DetectBatch", "code": "INVALID_ARGUMENT"}
    )
    car_before = _value("caurong_detection_confidence_count", {"vehicle_class": "car"})
    moto_sum_before = _value("caurong_detection_confidence_sum", {"vehicle_class": "motorbike"})
    invalid_before = _value("caurong_inference_frames_total", {"result": "invalid"})

    frames = [detector_pb2.DetectRequest(camera_id=f"cam{i}", frame_id=i, image=jpeg) for i in (1, 2)]
    frames.append(detector_pb2.DetectRequest(camera_id="cam3", frame_id=3, image=b"not a jpeg"))
    batch_stub.DetectBatch(detector_pb2.DetectBatchRequest(frames=frames), timeout=10)
    with pytest.raises(grpc.RpcError):
        batch_stub.DetectBatch(detector_pb2.DetectBatchRequest(frames=[]), timeout=10)

    assert (
        _value("caurong_inference_requests_total", {"method": "DetectBatch", "code": "OK"}) == ok_before + 1
    )
    assert (
        _value("caurong_inference_requests_total", {"method": "DetectBatch", "code": "INVALID_ARGUMENT"})
        == bad_before + 1
    )
    assert _value("caurong_detection_confidence_count", {"vehicle_class": "car"}) == car_before + 2
    # The motorbike outside the zone (0.3) is not counted: two frames x 0.6.
    assert _value("caurong_detection_confidence_sum", {"vehicle_class": "motorbike"}) == pytest.approx(
        moto_sum_before + 1.2
    )
    assert _value("caurong_inference_frames_total", {"result": "invalid"}) == invalid_before + 1


# --- Ingestion metrics ---------------------------------------------------------------------


def test_reader_exports_frame_time_features_and_drift():
    """Each sampled frame updates the camera's timestamp, features and drift z-scores."""
    reference = DriftReference.load(MONITORING / "drift_reference.json")
    reader = CameraReader("camT", "unused", BatchConfig(), None, Stats(), threading.Event(), reference)
    frame = cv2.imread(str(FRAME_PATH))
    before = _value("caurong_frames_sampled_total", {"camera": "camT"})
    reader._observe(frame, now=1234.0)
    assert _value("caurong_frames_sampled_total", {"camera": "camT"}) == before + 1
    assert _value("caurong_camera_last_frame_timestamp_seconds", {"camera": "camT"}) == 1234.0
    brightness = _value("caurong_image_feature", {"camera": "camT", "feature": "brightness"})
    assert brightness == pytest.approx(image_features(frame)["brightness"])
    for feature in FEATURES:
        assert (
            REGISTRY.get_sample_value("caurong_image_drift_zscore", {"camera": "camT", "feature": feature})
            is not None
        )


def test_failed_batch_is_counted_per_camera():
    """Frames lost in a failed call are counted against their own camera."""
    config = BatchConfig(sources=[], inference_addr=f"127.0.0.1:{_free_port()}", rpc_timeout_s=2)
    ingestor = BatchedIngestor(config)
    jpeg = FRAME_PATH.read_bytes()
    batch = [QueuedFrame(cam, 1, 0.0, jpeg, 0.0) for cam in ("camF1", "camF2", "camF2")]
    before = _value("caurong_frames_failed_total", {"camera": "camF2"})
    assert ingestor.send(batch) is None
    assert _value("caurong_frames_failed_total", {"camera": "camF2"}) == before + 2
    ingestor.channel.close()


# --- Prometheus and Grafana configuration --------------------------------------------------


def _exported_metric_names() -> set[str]:
    names = set()
    for module in (inference_metrics, ingestion_metrics):
        for value in vars(module).values():
            if isinstance(value, MetricWrapperBase):
                names.update(metric.name for metric in value.describe())
    return names


def _referenced_metric_names(text: str) -> set[str]:
    found = set(re.findall(r"\bcaurong_[a-z_]+", text))
    return {re.sub(r"_(bucket|sum|count|total|info)$", "", name) for name in found}


def test_alerts_and_dashboard_only_use_metrics_the_code_exports():
    """A renamed metric would silently empty a panel or disable an alert; this catches it."""
    exported = {re.sub(r"_(total|info)$", "", n) for n in _exported_metric_names()}
    alerts = (MONITORING / "prometheus" / "alerts.yml").read_text()
    dashboard = (MONITORING / "grafana" / "dashboards" / "caurong.json").read_text()
    missing = (_referenced_metric_names(alerts) | _referenced_metric_names(dashboard)) - exported
    assert not missing, f"not exported by any service: {sorted(missing)}"


def test_prometheus_scrapes_both_services_and_loads_the_rules():
    """Both services are scraped on the ports they listen on, and every alert has a summary."""
    config = yaml.safe_load((MONITORING / "prometheus" / "prometheus.yml").read_text())
    targets = {job["job_name"]: job["static_configs"][0]["targets"][0] for job in config["scrape_configs"]}
    assert targets["inference"] == "inference:9101"
    assert targets["ingestion"] == "ingestion:9102"
    rules = yaml.safe_load((MONITORING / "prometheus" / "alerts.yml").read_text())
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert {a["alert"] for a in alerts} >= {"InferenceDown", "CameraStale", "ImageDrift", "ConfidenceDrop"}
    assert all(a["annotations"]["summary"] for a in alerts)


def test_dashboard_panels_use_the_provisioned_datasource():
    """Every panel queries the Prometheus datasource that Grafana provisions (uid prometheus)."""
    dashboard = json.loads((MONITORING / "grafana" / "dashboards" / "caurong.json").read_text())
    datasources = yaml.safe_load(
        (MONITORING / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text()
    )
    uid = datasources["datasources"][0]["uid"]
    panels = [p for p in dashboard["panels"] if p["type"] != "row"]
    assert len(panels) >= 12
    assert all(t["datasource"]["uid"] == uid for p in panels for t in p["targets"])
