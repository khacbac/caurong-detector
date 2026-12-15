"""Integration tests for the VehicleDetector gRPC pipeline.

Covers the happy path (real frames through the real model), invalid inputs that
must return proper gRPC status codes, the streaming RPC, and the ingestion
client's behaviour when the inference server or the camera is unreachable.

Run with ``pytest`` (real local port) or ``pytest --grpc-fake-server`` (in-process).
"""

from __future__ import annotations

import cv2
import grpc
import numpy as np
import pytest

from inference_service.detector import CLASS_NAMES, parse_class_confidence
from protos import detector_pb2
from stream_ingestion.ingest import (
    IngestConfig,
    StreamIngestor,
    backoff_delays,
    encode_frame,
)
from tests.conftest import ASSETS

# The real server raises grpc.RpcError; the pytest-grpc fake server raises its own error type.
VALID_STATUS_ERRORS = (grpc.RpcError, Exception)


def _status(exc_info: pytest.ExceptionInfo) -> grpc.StatusCode:
    """Status code of a failed call, for both the real and the fake pytest-grpc server."""
    return exc_info.value.code()


# --- happy paths ---------------------------------------------------------------------------


def test_health_check_reports_project_classes(grpc_stub):
    """HealthCheck answers ready and lists the 4 project classes."""
    reply = grpc_stub.HealthCheck(detector_pb2.HealthCheckRequest())
    assert reply.ready
    assert list(reply.classes) == list(CLASS_NAMES)
    assert reply.model_path.endswith(".pt")


def test_detect_returns_custom_classes_and_valid_boxes(grpc_stub, frame_bytes):
    """A real frame returns project classes, boxes inside the image and consistent zone counts."""
    reply = grpc_stub.Detect(detector_pb2.DetectRequest(image=frame_bytes, camera_id="cam-1", frame_id=42))
    assert reply.camera_id == "cam-1" and reply.frame_id == 42
    assert (reply.image_width, reply.image_height) == (1290, 726)
    assert len(reply.detections) > 0
    for det in reply.detections:
        assert det.class_name in CLASS_NAMES
        assert CLASS_NAMES[det.class_id] == det.class_name
        assert 0.0 < det.confidence <= 1.0
        assert 0 <= det.box.x1 < det.box.x2 <= reply.image_width
        assert 0 <= det.box.y1 < det.box.y2 <= reply.image_height
    in_roi = sum(1 for det in reply.detections if det.in_roi)
    assert sum(reply.roi_counts.values()) == in_roi
    # Rush-hour frame: the counting zone is busy (manual count: 41 cars, 110 motorbikes).
    assert reply.roi_counts["car"] >= 20
    assert reply.roi_counts["motorbike"] >= 10


def test_detect_maps_boxes_to_the_size_sent(grpc_stub, frame_bytes):
    """Boxes come back in the coordinates of the image actually sent."""
    image = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
    small = cv2.resize(image, (645, 363))
    ok, buffer = cv2.imencode(".jpg", small)
    assert ok
    reply = grpc_stub.Detect(detector_pb2.DetectRequest(image=buffer.tobytes()))
    assert (reply.image_width, reply.image_height) == (645, 363)
    assert all(det.box.x2 <= 645 and det.box.y2 <= 363 for det in reply.detections)


def test_higher_confidence_returns_fewer_detections(grpc_stub, frame_bytes):
    """The per-request confidence override filters detections."""
    loose = grpc_stub.Detect(detector_pb2.DetectRequest(image=frame_bytes, confidence=0.15))
    strict = grpc_stub.Detect(detector_pb2.DetectRequest(image=frame_bytes, confidence=0.6))
    assert len(strict.detections) < len(loose.detections)
    assert all(det.confidence >= 0.6 for det in strict.detections)


def test_stream_detect_answers_every_frame_in_order(grpc_stub, frame_bytes, quiet_frame_bytes):
    """StreamDetect answers each frame once, in order."""
    frames = [frame_bytes, quiet_frame_bytes, frame_bytes]
    requests = (
        detector_pb2.DetectRequest(image=data, camera_id="cam-2", frame_id=i)
        for i, data in enumerate(frames, start=1)
    )
    replies = list(grpc_stub.StreamDetect(requests))
    assert [r.frame_id for r in replies] == [1, 2, 3]
    assert replies[0].roi_counts == replies[2].roi_counts  # same frame, same answer


# --- invalid inputs ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload, reason",
    [
        (b"", "empty"),
        (b"\x00\x01not-an-image" * 50, "not a decodable image"),
    ],
)
def test_bad_payload_is_invalid_argument(grpc_stub, payload, reason):
    """Empty or non-image payloads are rejected with INVALID_ARGUMENT."""
    with pytest.raises(VALID_STATUS_ERRORS) as exc_info:
        grpc_stub.Detect(detector_pb2.DetectRequest(image=payload))
    assert _status(exc_info) == grpc.StatusCode.INVALID_ARGUMENT
    assert reason in exc_info.value.details()


def test_truncated_jpeg_is_invalid_argument(grpc_stub, frame_bytes):
    """A cut-off JPEG is rejected with INVALID_ARGUMENT."""
    with pytest.raises(VALID_STATUS_ERRORS) as exc_info:
        grpc_stub.Detect(detector_pb2.DetectRequest(image=frame_bytes[:200]))
    assert _status(exc_info) == grpc.StatusCode.INVALID_ARGUMENT


def test_tiny_image_is_invalid_argument(grpc_stub):
    """Images smaller than the minimum side are rejected with INVALID_ARGUMENT."""
    ok, buffer = cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))
    assert ok
    with pytest.raises(VALID_STATUS_ERRORS) as exc_info:
        grpc_stub.Detect(detector_pb2.DetectRequest(image=buffer.tobytes()))
    assert _status(exc_info) == grpc.StatusCode.INVALID_ARGUMENT
    assert "too small" in exc_info.value.details()


def test_out_of_range_confidence_is_invalid_argument(grpc_stub, frame_bytes):
    """A confidence outside [0, 1) is rejected with INVALID_ARGUMENT."""
    with pytest.raises(VALID_STATUS_ERRORS) as exc_info:
        grpc_stub.Detect(detector_pb2.DetectRequest(image=frame_bytes, confidence=1.5))
    assert _status(exc_info) == grpc.StatusCode.INVALID_ARGUMENT


# --- ingestion client: connection issues -----------------------------------------------------


def test_ingestion_survives_unreachable_inference_server(frame_bytes):
    """A dead inference server makes the client skip the frame, not crash."""
    config = IngestConfig(inference_addr="127.0.0.1:1", rpc_timeout_s=2)
    ingestor = StreamIngestor(config)
    assert ingestor.send(frame_bytes, frame_id=1, captured_at=0.0) is None
    assert ingestor.frames_failed == 1


def test_ingestion_gives_up_on_dead_camera_after_max_reconnects(tmp_path):
    """A camera that never answers is retried with backoff, then abandoned."""
    config = IngestConfig(
        source="rtsp://127.0.0.1:1/missing",
        inference_addr="127.0.0.1:1",
        output_csv=str(tmp_path / "counts.csv"),
        reconnect_initial_s=0.05,
        reconnect_max_s=0.1,
        max_reconnects=3,
    )
    ingestor = StreamIngestor(config)
    ingestor.run()
    assert ingestor.reconnects == 3
    assert ingestor.frames_sent == 0


def test_ingestion_reads_a_video_and_records_counts(request, grpc_server, grpc_addr, tmp_path):
    """End to end through a real port: a short clip in, one CSV row per analysed frame out."""
    if request.config.getoption("grpc-fake"):
        pytest.skip("needs a real gRPC port")
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5, (1280, 720))
    still = cv2.resize(cv2.imread(str(ASSETS / "frame_17_busy.jpg")), (1280, 720))
    for _ in range(10):
        writer.write(still)
    writer.release()
    output = tmp_path / "counts.csv"
    config = IngestConfig(
        source=str(clip),
        inference_addr=grpc_addr,
        sample_interval_s=0,
        output_csv=str(output),
        max_frames=2,
        max_reconnects=1,
    )
    ingestor = StreamIngestor(config)
    ingestor.run()
    rows = output.read_text().strip().splitlines()
    assert rows[0].startswith("captured_at,camera_id,frame_id,car,motorbike")
    assert len(rows) == 3
    assert ingestor.frames_sent == 2


# --- helpers -------------------------------------------------------------------------------


def test_encode_frame_downsamples_and_compresses():
    """Frames are resized to the target size and JPEG-compressed."""
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    jpeg = encode_frame(frame, (1290, 725), quality=85)
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (725, 1290, 3)
    assert len(jpeg) < frame.nbytes / 3


def test_backoff_doubles_up_to_the_cap():
    """Reconnect delays double and stop at the cap."""
    next_delay = backoff_delays(1, 8)
    assert [next_delay() for _ in range(6)] == [1, 2, 4, 8, 8, 8]


def test_class_thresholds_parse_and_reject_bad_input():
    """Per-class thresholds parse from the env format and reject bad names or values."""
    assert parse_class_confidence("car=0.45, motorbike=0.25") == {"car": 0.45, "motorbike": 0.25}
    assert parse_class_confidence("") == {}
    for bad in ("plane=0.3", "car=1.5"):
        with pytest.raises(ValueError):
            parse_class_confidence(bad)
