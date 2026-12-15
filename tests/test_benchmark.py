"""Lab 2 tests: compiled engines, the batched gRPC server, multi-camera batching and load limits.

The latency budget comes from the deployment target: 8 cameras sampled every
15 seconds means one batch of 8 frames must be answered within 15 seconds, i.e.
at least 8 / 15 = 0.53 frames per second. Override with ``LATENCY_BUDGET_S``.

Tests that need the exported models are skipped until ``export_accelerated.py`` has run.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import grpc
import numpy as np
import pytest

from inference_service.detector_accelerated import (
    ACCELERATED_DIR,
    AcceleratedVehicleDetector,
    engine_candidates,
    select_engine,
)
from inference_service.server_accelerated import build_server
from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion.ingest_batched import BatchConfig, BatchedIngestor, QueuedFrame, collect_batch
from tests.conftest import ROOT

EVAL_FRAMES = sorted((ROOT / "data" / "eval" / "frames").glob("*.jpg"))
REPORT = ACCELERATED_DIR / "export_report.json"
LATENCY_BUDGET_S = float(os.getenv("LATENCY_BUDGET_S", "15"))
CAMERAS = 8

needs_exports = pytest.mark.skipif(not REPORT.exists(), reason="run export_accelerated.py first")


@pytest.fixture(scope="module")
def jpegs() -> list[bytes]:
    """Return the 9 hand-counted evaluation frames as JPEG bytes."""
    return [path.read_bytes() for path in EVAL_FRAMES]


@pytest.fixture(scope="module")
def detector() -> AcceleratedVehicleDetector:
    """Load the fastest engine available on this machine."""
    return AcceleratedVehicleDetector(select_engine("auto"), max_batch_frames=CAMERAS)


@pytest.fixture(scope="module")
def server_addr(detector):
    """Run the batched server on a free local port; return its address."""
    import socket

    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    server = build_server(detector, port)
    server.start()
    yield f"localhost:{port}"
    server.stop(0)


@pytest.fixture(scope="module")
def stub(server_addr):
    """Return a client stub connected to the batched server."""
    channel = grpc.insecure_channel(server_addr, options=[("grpc.max_send_message_length", 64 << 20)])
    yield detector_pb2_grpc.VehicleDetectorStub(channel)
    channel.close()


def _batch(jpegs: list[bytes], size: int) -> detector_pb2.DetectBatchRequest:
    """Build a DetectBatch request with ``size`` frames from different cameras."""
    return detector_pb2.DetectBatchRequest(
        frames=[
            detector_pb2.DetectRequest(image=jpegs[i % len(jpegs)], camera_id=f"cam{i + 1}", frame_id=i)
            for i in range(size)
        ]
    )


# --- compiled models --------------------------------------------------------------------------


@needs_exports
def test_auto_picks_the_first_available_engine_in_priority_order():
    """Auto selection returns the highest-priority runtime that exists on this machine."""
    expected = next(spec for spec in engine_candidates() if spec.available())
    assert select_engine("auto") == expected
    assert expected.name != "pytorch"


@needs_exports
def test_reduced_precision_models_are_smaller():
    """FP16 exports are about half the FP32 size and INT8 about a quarter."""
    sizes = {name: entry["size_mb"] for name, entry in json.loads(REPORT.read_text()).items()}
    for runtime in ("onnx", "openvino"):
        if f"{runtime}_fp32" in sizes and f"{runtime}_fp16" in sizes:
            assert sizes[f"{runtime}_fp16"] < 0.6 * sizes[f"{runtime}_fp32"]
    if "openvino_int8" in sizes:
        assert sizes["openvino_int8"] < 0.35 * sizes["openvino_fp32"]


def test_unknown_engine_is_rejected():
    """Forcing an engine name that does not exist fails clearly."""
    with pytest.raises(ValueError):
        select_engine("tpu_fp8")


def test_batch_gives_the_same_counts_as_single_frames(detector, jpegs):
    """Batching only changes speed: counts match frame-by-frame inference (within 1)."""
    images = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs[:3]]
    batched = detector.detect_batch(images)
    for image, together in zip(images, batched, strict=True):
        alone = detector.detect(image)
        for name, count in alone.roi_counts.items():
            assert abs(together.roi_counts[name] - count) <= 1


# --- batched gRPC server ----------------------------------------------------------------------


def test_health_reports_engine_and_batch_limit(stub, detector):
    """HealthCheck exposes which runtime serves requests and the batch limit."""
    reply = stub.HealthCheck(detector_pb2.HealthCheckRequest())
    assert reply.engine == detector.engine.name
    assert reply.max_batch_frames == CAMERAS


def test_detect_batch_answers_every_camera_in_order(stub, jpegs):
    """A full batch of 8 frames comes back with one result per camera, in order."""
    reply = stub.DetectBatch(_batch(jpegs, CAMERAS))
    assert reply.frames_processed == CAMERAS
    assert [r.camera_id for r in reply.results] == [f"cam{i}" for i in range(1, CAMERAS + 1)]
    assert all(not r.error and sum(r.roi_counts.values()) > 0 for r in reply.results)
    assert reply.batch_inference_ms > 0


def test_one_corrupt_frame_does_not_fail_the_batch(stub, jpegs):
    """A bad frame gets an error message; the others are still processed."""
    request = _batch(jpegs, 3)
    request.frames[1].image = b"\x00broken"
    reply = stub.DetectBatch(request)
    assert reply.frames_processed == 2
    assert reply.results[1].error and not reply.results[1].detections
    assert not reply.results[0].error and not reply.results[2].error


@pytest.mark.parametrize("size", [0, CAMERAS + 1])
def test_empty_or_oversized_batch_is_invalid_argument(stub, jpegs, size):
    """Batches outside 1..max_batch_frames are rejected as a whole."""
    with pytest.raises(grpc.RpcError) as exc_info:
        stub.DetectBatch(_batch(jpegs, size))
    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT


# --- load ---------------------------------------------------------------------------------------


def _timed(call, repeats: int = 3) -> list[float]:
    """Time ``repeats`` calls after one warm-up call, in seconds."""
    call()  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return times


def test_full_batch_meets_the_real_time_budget(stub, jpegs):
    """8 cameras every 15 s: a batch of 8 frames must come back within the budget."""
    times = _timed(lambda: stub.DetectBatch(_batch(jpegs, CAMERAS), timeout=120))
    assert max(times) < LATENCY_BUDGET_S
    assert CAMERAS / (sum(times) / len(times)) >= CAMERAS / 15


def test_batching_does_not_reduce_throughput(stub, jpegs):
    """Frames per second with batches of 8 stays at least 70 % of one-frame calls."""
    single = sum(_timed(lambda: stub.DetectBatch(_batch(jpegs, 1), timeout=60))) / 3
    batched = sum(_timed(lambda: stub.DetectBatch(_batch(jpegs, CAMERAS), timeout=120))) / 3
    assert CAMERAS / batched >= 0.7 * (1 / single)


# --- client-side batching -----------------------------------------------------------------------


def test_collect_batch_stops_at_batch_size_or_deadline():
    """The batcher sends a full batch at once, and a partial one when the oldest frame is due."""
    frames: queue.Queue = queue.Queue()
    stop = threading.Event()
    for i in range(5):
        frames.put(QueuedFrame(f"cam{i}", i, 0.0, b"", time.perf_counter()))
    assert len(collect_batch(frames, batch_size=3, max_wait_ms=500, stop=stop)) == 3
    start = time.perf_counter()
    assert len(collect_batch(frames, batch_size=3, max_wait_ms=100, stop=stop)) == 2
    assert time.perf_counter() - start < 1.0
    assert collect_batch(frames, batch_size=3, max_wait_ms=100, stop=stop) == []


def test_ingestor_batches_frames_from_several_cameras(server_addr, tmp_path: Path):
    """Three camera clips through the batched ingestor end up as rows of multi-frame batches."""
    still = cv2.resize(cv2.imread(str(EVAL_FRAMES[0])), (1280, 720))
    sources = []
    for i in range(3):
        clip = tmp_path / f"cam{i + 1}.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5, (1280, 720))
        for _ in range(4):
            writer.write(still)
        writer.release()
        sources.append(str(clip))
    output = tmp_path / "counts.csv"
    config = BatchConfig(
        sources=sources,
        inference_addr=server_addr,
        sample_interval_s=0,
        batch_size=3,
        max_wait_ms=2000,
        output_csv=str(output),
        max_frames=6,
        max_reconnects=1,
        reconnect_initial_s=0.05,
    )
    ingestor = BatchedIngestor(config)
    ingestor.run()
    rows = output.read_text().strip().splitlines()[1:]
    cameras = {row.split(",")[1] for row in rows}
    batch_sizes = {int(row.split(",")[8]) for row in rows}
    assert len(rows) >= 6
    assert cameras == {"cam1", "cam2", "cam3"}
    assert max(batch_sizes) > 1
