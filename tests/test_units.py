"""Unit tests for configuration, start-up checks and failure paths.

These tests use small fakes instead of the real model, so they run in seconds and
cover the branches the integration tests in ``test_grpc.py`` and
``test_benchmark.py`` never reach: the Docker health check, engine selection
errors, a model that crashes, unreachable servers and cameras that never open.
"""

from __future__ import annotations

import socket
import sys
import threading
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import pytest

from inference_service import healthcheck
from inference_service.detector import CLASS_NAMES, DetectionResult
from inference_service.detector_accelerated import (
    AcceleratedVehicleDetector,
    from_environment,
    select_engine,
)
from inference_service.server import VehicleDetectorServicer
from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion import ingest, ingest_batched
from stream_ingestion.ingest_batched import BatchConfig, BatchedIngestor, CameraReader, QueuedFrame, Stats

ROOT = Path(__file__).resolve().parent.parent
FRAME = (ROOT / "tests" / "assets" / "frame_03_quiet.jpg").read_bytes()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeDetector:
    """Stands in for :class:`VehicleDetector`: a fixed answer, or an exception."""

    model_path = "fake.pt"
    device = "cpu"

    def __init__(self, fail: bool = False) -> None:
        """Answer normally, or raise on every call when ``fail`` is set."""
        self.fail = fail

    def detect(self, image: np.ndarray, confidence: float | None = None) -> DetectionResult:
        """Return an empty result with zero counts, or raise like a crashed model."""
        if self.fail:
            raise RuntimeError("model crashed")
        return DetectionResult(
            detections=[],
            width=image.shape[1],
            height=image.shape[0],
            inference_ms=1.0,
            roi_counts=dict.fromkeys(CLASS_NAMES, 0),
        )


@pytest.fixture
def fake_server():
    """Start real gRPC servers around fake detectors; each call returns the server's port."""
    servers = []

    def start(detector: FakeDetector) -> int:
        port = _free_port()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        detector_pb2_grpc.add_VehicleDetectorServicer_to_server(VehicleDetectorServicer(detector), server)
        server.add_insecure_port(f"127.0.0.1:{port}")
        server.start()
        servers.append(server)
        return port

    yield start
    for server in servers:
        server.stop(grace=None)


# --- Docker health check -------------------------------------------------------------------


def test_healthcheck_passes_when_the_server_answers(fake_server, monkeypatch):
    """The Docker health check exits 0 once the server answers HealthCheck."""
    monkeypatch.setenv("GRPC_PORT", str(fake_server(FakeDetector())))
    assert healthcheck.main() == 0


def test_healthcheck_fails_when_nothing_listens(monkeypatch):
    """The health check exits 1 while the server is not up yet."""
    monkeypatch.setenv("GRPC_PORT", str(_free_port()))
    assert healthcheck.main() == 1


# --- Inference service failure paths -------------------------------------------------------


def test_model_crash_becomes_internal_status(fake_server):
    """An exception inside the model reaches the client as INTERNAL, not as a hang."""
    port = fake_server(FakeDetector(fail=True))
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = detector_pb2_grpc.VehicleDetectorStub(channel)
        with pytest.raises(grpc.RpcError) as error:
            stub.Detect(detector_pb2.DetectRequest(camera_id="cam1", frame_id=1, image=FRAME), timeout=10)
    assert error.value.code() == grpc.StatusCode.INTERNAL


def test_every_class_is_reported_even_when_empty(fake_server):
    """Every project class appears in roi_counts, even with zero vehicles."""
    port = fake_server(FakeDetector())
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = detector_pb2_grpc.VehicleDetectorStub(channel)
        reply = stub.Detect(detector_pb2.DetectRequest(camera_id="cam1", frame_id=7, image=FRAME), timeout=10)
    assert reply.frame_id == 7
    assert set(reply.roi_counts) == set(CLASS_NAMES)


# --- Engine selection ----------------------------------------------------------------------


def test_missing_named_engine_is_reported(tmp_path):
    """Asking for an engine that was never exported fails with a clear error."""
    with pytest.raises(FileNotFoundError):
        select_engine("onnx_fp32", tmp_path)


def test_auto_falls_back_to_pytorch_without_exports(tmp_path):
    """Without exported models, auto selection falls back to the PyTorch weights."""
    assert select_engine("auto", tmp_path).name == "pytorch"


def test_batch_limits_are_checked_before_the_model_runs():
    """Empty and oversized batches are refused before any inference."""
    detector = object.__new__(AcceleratedVehicleDetector)
    detector.max_batch_frames = 2
    with pytest.raises(ValueError, match="empty"):
        detector.detect_batch([])
    with pytest.raises(ValueError, match="exceeds"):
        detector.detect_batch([np.zeros((8, 8, 3), np.uint8)] * 3)


def test_detector_is_built_from_environment(monkeypatch):
    """ENGINE and MAX_BATCH_FRAMES configure the accelerated detector."""
    monkeypatch.setenv("ENGINE", "openvino_int8")
    monkeypatch.setenv("MAX_BATCH_FRAMES", "4")
    monkeypatch.setenv("CLASS_CONFIDENCE", "car=0.5")
    detector = from_environment()
    assert detector.engine.name == "openvino_int8"
    assert detector.max_batch_frames == 4


# --- Ingestion configuration and failure paths ---------------------------------------------


def test_single_camera_settings_come_from_environment_and_flags(monkeypatch):
    """Environment variables set the defaults and command-line flags override them."""
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/live")
    monkeypatch.setenv("SAMPLE_INTERVAL_S", "5")
    monkeypatch.setattr(sys, "argv", ["ingest", "--camera-id", "west", "--max-frames", "3"])
    config = ingest.parse_args()
    assert config.source == "rtsp://cam/live"
    assert config.sample_interval_s == 5
    assert config.camera_id == "west"
    assert config.max_frames == 3


def test_batched_settings_expand_the_rtsp_base(monkeypatch):
    """Without CAMERA_URLS, the cameras are named RTSP_BASE1..N."""
    monkeypatch.delenv("CAMERA_URLS", raising=False)
    monkeypatch.setenv("RTSP_BASE", "rtsp://sim:8554/cam")
    monkeypatch.setattr(sys, "argv", ["ingest_batched", "--cameras", "3", "--batch-size", "3"])
    config = ingest_batched.parse_args()
    assert config.sources == ["rtsp://sim:8554/cam1", "rtsp://sim:8554/cam2", "rtsp://sim:8554/cam3"]
    assert config.batch_size == 3


def test_explicit_camera_urls_win(monkeypatch):
    """CAMERA_URLS takes precedence over RTSP_BASE."""
    monkeypatch.setenv("CAMERA_URLS", "rtsp://a/1, rtsp://b/2")
    monkeypatch.setattr(sys, "argv", ["ingest_batched"])
    assert ingest_batched.parse_args().sources == ["rtsp://a/1", "rtsp://b/2"]


def test_camera_that_never_opens_gives_up_after_max_reconnects(tmp_path):
    """A dead camera is retried with backoff, then abandoned without blocking the others."""
    config = BatchConfig(reconnect_initial_s=0.01, reconnect_max_s=0.01, max_reconnects=2)
    stats = Stats()
    reader = CameraReader("cam1", str(tmp_path / "missing.mp4"), config, None, stats, threading.Event())
    reader.run()
    assert stats.reconnects == 2


def test_unreachable_server_counts_the_batch_as_failed():
    """A batch that cannot reach the server is counted as failed, not lost silently."""
    config = BatchConfig(sources=[], inference_addr=f"127.0.0.1:{_free_port()}", rpc_timeout_s=2)
    ingestor = BatchedIngestor(config)
    frame = QueuedFrame(camera_id="cam1", frame_id=1, captured_at=0.0, jpeg=FRAME, queued_at=0.0)
    assert ingestor.send([frame, frame]) is None
    assert ingestor.stats.failed == 2
    ingestor.channel.close()
