"""Multi-camera ingestion with client-side batching (Lab 2).

One reader thread per camera keeps its RTSP stream drained and, on every tick
of a shared clock (every ``SAMPLE_INTERVAL_S`` seconds), pushes a JPEG of the
latest frame into a shared, bounded queue. Because all cameras sample on the
same ticks, their frames arrive together and fill one batch. A batcher thread
takes frames from that queue and sends them to the inference service in one
``DetectBatch`` call as soon as either

* ``BATCH_SIZE`` frames are waiting, or
* the oldest waiting frame has waited ``MAX_WAIT_MS`` milliseconds,

so a quiet period never holds frames back for long. When the queue is full
(the server cannot keep up) the newest frame is dropped and counted, rather
than letting latency grow without bound. Each camera reconnects on its own with
exponential backoff; a failed RPC drops that batch and the loop goes on.

Configuration (environment variables or flags):

======================  =====================================  ====================================
Variable                Default                                Meaning
======================  =====================================  ====================================
CAMERA_URLS             (empty)                                Comma-separated streams; overrides
                                                               RTSP_BASE / NUM_CAMERAS
RTSP_BASE               rtsp://localhost:8554/cam              Stream N is ``<base>N``
NUM_CAMERAS             8                                      Number of simulated cameras
INFERENCE_ADDR          localhost:50051                        Accelerated gRPC server
SAMPLE_INTERVAL_S       15                                     Seconds between frames, per camera
BATCH_SIZE              8                                      Frames per DetectBatch call
MAX_WAIT_MS             1000                                   Longest a frame waits for a batch
QUEUE_SIZE              32                                     Frames buffered before dropping
OUTPUT_CSV              output/counts_batched.csv              One row per analysed frame
MAX_FRAMES              0                                      Stop after N frames (0 = never)
METRICS_PORT            9102                                   Prometheus endpoint (0 = off)
DRIFT_REFERENCE         monitoring/drift_reference.json        Reference for the image drift
                                                               z-scores (missing file: features only)
VIEWER_PORT             0                                      Live viewer page (0 = off), see
                                                               ``stream_ingestion.viewer``
HLS_UPSTREAM            (empty)                                Cameras' HLS output for the viewer,
                                                               e.g. http://rtsp-server:8888
======================  =====================================  ====================================

Run with ``python -m stream_ingestion.ingest_batched``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import queue
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import grpc
import numpy as np
from prometheus_client import start_http_server

from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion import metrics, viewer
from stream_ingestion.drift import DriftReference, image_features
from stream_ingestion.ingest import backoff_delays, encode_frame
from stream_ingestion.viewer import LiveBoard

LOG = logging.getLogger("stream_ingestion.batched")
CSV_FIELDS = [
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
]


@dataclass
class BatchConfig:
    """Settings for the multi-camera ingestor."""

    sources: list[str] = field(default_factory=list)
    inference_addr: str = "localhost:50051"
    sample_interval_s: float = 15.0
    batch_size: int = 8
    max_wait_ms: float = 1000.0
    queue_size: int = 32
    frame_size: tuple[int, int] = (1290, 725)
    jpeg_quality: int = 85
    output_csv: str = "output/counts_batched.csv"
    max_frames: int = 0
    rpc_timeout_s: float = 120.0
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 30.0
    max_reconnects: int = 0
    metrics_port: int = 0
    drift_reference: str = ""
    viewer_port: int = 0
    hls_upstream: str = ""


@dataclass
class QueuedFrame:
    """A sampled, encoded frame waiting for its batch."""

    camera_id: str
    frame_id: int
    captured_at: float
    jpeg: bytes
    queued_at: float


@dataclass
class Stats:
    """Counters shared by the threads (updated under a lock)."""

    sampled: int = 0
    dropped: int = 0
    sent: int = 0
    failed: int = 0
    batches: int = 0
    reconnects: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, **counts: int) -> None:
        """Increment several counters atomically."""
        with self.lock:
            for name, value in counts.items():
                setattr(self, name, getattr(self, name) + value)


class CameraReader(threading.Thread):
    """Reads one stream and enqueues a frame every ``sample_interval_s`` seconds."""

    def __init__(
        self,
        camera_id: str,
        source: str,
        config: BatchConfig,
        frames: queue.Queue,
        stats: Stats,
        stop: threading.Event,
        reference: DriftReference | None = None,
        board: LiveBoard | None = None,
    ) -> None:
        """Keep references to the shared queue, counters, stop flag, drift reference and viewer board."""
        super().__init__(name=f"reader-{camera_id}", daemon=True)
        self.camera_id, self.source, self.config = camera_id, source, config
        self.frames, self.stats, self.stop = frames, stats, stop
        self.reference = reference
        self.board = board

    def _observe(self, frame: np.ndarray, now: float) -> None:
        """Export the frame's time and image features, and their drift from the reference."""
        metrics.FRAMES_SAMPLED.labels(self.camera_id).inc()
        metrics.LAST_FRAME.labels(self.camera_id).set(now)
        features = image_features(frame)
        for name, value in features.items():
            metrics.IMAGE_FEATURE.labels(self.camera_id, name).set(value)
        if self.reference is not None:
            zscores = self.reference.zscores(features)
            for name, z in zscores.items():
                metrics.DRIFT_ZSCORE.labels(self.camera_id, name).set(z)
            if self.board is not None:
                self.board.observe_drift(self.camera_id, zscores)

    def _open(self) -> cv2.VideoCapture | None:
        """Open the stream, retrying with exponential backoff."""
        next_delay = backoff_delays(self.config.reconnect_initial_s, self.config.reconnect_max_s)
        attempts = 0
        while not self.stop.is_set():
            capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if capture.isOpened():
                LOG.info("%s connected to %s", self.camera_id, self.source)
                return capture
            capture.release()
            attempts += 1
            self.stats.add(reconnects=1)
            metrics.RECONNECTS.labels(self.camera_id).inc()
            if self.config.max_reconnects and attempts >= self.config.max_reconnects:
                LOG.error("%s: giving up on %s", self.camera_id, self.source)
                return None
            delay = next_delay()
            LOG.warning("%s: cannot open %s, retrying in %.0f s", self.camera_id, self.source, delay)
            self.stop.wait(delay)
        return None

    def run(self) -> None:
        """Grab every frame, sample on the interval, encode and enqueue."""
        frame_id = 0
        while not self.stop.is_set():
            capture = self._open()
            if capture is None:
                return
            last_tick = -1
            while not self.stop.is_set():
                if not capture.grab():
                    LOG.warning("%s: stream dropped, reconnecting", self.camera_id)
                    break
                now = time.time()
                # Every camera samples on the same wall-clock ticks, so the frames of one tick
                # reach the queue together and leave in one batch.
                interval = self.config.sample_interval_s
                tick = int(now // interval) if interval > 0 else last_tick + 1  # interval 0: every frame
                if tick == last_tick:
                    continue
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    continue
                last_tick = tick
                self._observe(frame, now)
                frame_id += 1
                item = QueuedFrame(
                    camera_id=self.camera_id,
                    frame_id=frame_id,
                    captured_at=now,
                    jpeg=encode_frame(frame, self.config.frame_size, self.config.jpeg_quality),
                    queued_at=time.perf_counter(),
                )
                try:
                    self.frames.put_nowait(item)
                    self.stats.add(sampled=1)
                except queue.Full:
                    metrics.FRAMES_DROPPED.labels(self.camera_id).inc()
                    self.stats.add(sampled=1, dropped=1)
                    LOG.warning("%s: queue full, frame %d dropped", self.camera_id, frame_id)
            capture.release()


def collect_batch(frames: queue.Queue, batch_size: int, max_wait_ms: float, stop: threading.Event) -> list:
    """Wait for the first frame, then gather more until the batch is full or the oldest is due.

    Returns an empty list if nothing arrived within one second (so the caller can check ``stop``).
    """
    try:
        first = frames.get(timeout=1.0)
    except queue.Empty:
        return []
    batch = [first]
    deadline = first.queued_at + max_wait_ms / 1000
    while len(batch) < batch_size and not stop.is_set():
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        try:
            batch.append(frames.get(timeout=remaining))
        except queue.Empty:
            break
    return batch


class BatchedIngestor:
    """Runs the camera readers and the batcher until stopped or ``max_frames`` is reached."""

    def __init__(
        self, config: BatchConfig, stop: threading.Event | None = None, board: LiveBoard | None = None
    ) -> None:
        """Create the queue, the gRPC stub and one reader per source."""
        self.config = config
        self.board = board
        self.stop = stop or threading.Event()
        self.stats = Stats()
        self.frames: queue.Queue = queue.Queue(maxsize=config.queue_size)
        self.channel = grpc.insecure_channel(
            config.inference_addr, options=[("grpc.max_send_message_length", 64 * 1024 * 1024)]
        )
        self.stub = detector_pb2_grpc.VehicleDetectorStub(self.channel)
        reference = None
        if config.drift_reference and Path(config.drift_reference).exists():
            reference = DriftReference.load(config.drift_reference)
            LOG.info("drift reference: %d frames from %s", reference.frames, reference.source)
        self.readers = [
            CameraReader(f"cam{i}", source, config, self.frames, self.stats, self.stop, reference, board)
            for i, source in enumerate(config.sources, start=1)
        ]

    def send(self, batch: list[QueuedFrame]) -> detector_pb2.DetectBatchResponse | None:
        """Send one batch; return ``None`` if the RPC fails."""
        request = detector_pb2.DetectBatchRequest(
            frames=[
                detector_pb2.DetectRequest(
                    image=item.jpeg,
                    camera_id=item.camera_id,
                    frame_id=item.frame_id,
                    captured_at=item.captured_at,
                )
                for item in batch
            ]
        )
        try:
            return self.stub.DetectBatch(request, timeout=self.config.rpc_timeout_s)
        except grpc.RpcError as error:
            self.stats.add(failed=len(batch))
            for item in batch:
                metrics.FRAMES_FAILED.labels(item.camera_id).inc()
            LOG.warning("batch of %d frames failed: %s %s", len(batch), error.code().name, error.details())
            return None

    def run(self) -> None:
        """Start the readers, then batch, send and record until told to stop."""
        output = Path(self.config.output_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        new_file = not output.exists() or output.stat().st_size == 0
        for reader in self.readers:
            reader.start()
        with output.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if new_file:
                writer.writeheader()
            while not self.stop.is_set():
                if not any(reader.is_alive() for reader in self.readers) and self.frames.empty():
                    break
                batch = collect_batch(self.frames, self.config.batch_size, self.config.max_wait_ms, self.stop)
                metrics.QUEUE_FRAMES.set(self.frames.qsize())
                if not batch:
                    continue
                sent_at = time.perf_counter()
                reply = self.send(batch)
                if reply is None:
                    continue
                round_trip_ms = (time.perf_counter() - sent_at) * 1000
                self.stats.add(sent=len(batch), batches=1)
                metrics.BATCH_FRAMES.observe(len(batch))
                metrics.ROUND_TRIP.observe(round_trip_ms / 1000)
                for item, result in zip(batch, reply.results, strict=True):
                    counts = dict(result.roi_counts)
                    metrics.QUEUE_WAIT.observe(sent_at - item.queued_at)
                    if self.board is not None:
                        self.board.update(item.camera_id, item.jpeg, item.captured_at, result)
                    if not result.error:
                        metrics.FRAMES_SENT.labels(item.camera_id).inc()
                        for name in ("car", "motorbike", "bus", "truck"):
                            metrics.VEHICLES.labels(item.camera_id, name).set(counts.get(name, 0))
                    writer.writerow(
                        {
                            "captured_at": time.strftime(
                                "%Y-%m-%dT%H:%M:%S", time.localtime(item.captured_at)
                            ),
                            "camera_id": item.camera_id,
                            "frame_id": item.frame_id,
                            "car": counts.get("car", 0),
                            "motorbike": counts.get("motorbike", 0),
                            "bus": counts.get("bus", 0),
                            "truck": counts.get("truck", 0),
                            "detections": len(result.detections),
                            "batch_size": len(batch),
                            "queue_wait_ms": round((sent_at - item.queued_at) * 1000, 1),
                            "batch_round_trip_ms": round(round_trip_ms, 1),
                            "error": result.error,
                        }
                    )
                handle.flush()
                LOG.info(
                    "batch of %d frames (%s) on %s: %.0f ms",
                    len(batch),
                    ",".join(item.camera_id for item in batch),
                    reply.engine,
                    round_trip_ms,
                )
                if self.config.max_frames and self.stats.sent >= self.config.max_frames:
                    self.stop.set()
        self.stop.set()
        for reader in self.readers:
            reader.join(timeout=5)
        self.channel.close()


def parse_args() -> BatchConfig:
    """Build the configuration from environment variables, overridden by flags."""
    env = os.environ
    parser = argparse.ArgumentParser(
        description="Batch frames from several cameras for the accelerated detector."
    )
    parser.add_argument("--camera-urls", default=env.get("CAMERA_URLS", ""))
    parser.add_argument("--rtsp-base", default=env.get("RTSP_BASE", "rtsp://localhost:8554/cam"))
    parser.add_argument("--cameras", type=int, default=int(env.get("NUM_CAMERAS", 8)))
    parser.add_argument("--inference-addr", default=env.get("INFERENCE_ADDR", "localhost:50051"))
    parser.add_argument("--interval", type=float, default=float(env.get("SAMPLE_INTERVAL_S", 15)))
    parser.add_argument("--batch-size", type=int, default=int(env.get("BATCH_SIZE", 8)))
    parser.add_argument("--max-wait-ms", type=float, default=float(env.get("MAX_WAIT_MS", 1000)))
    parser.add_argument("--queue-size", type=int, default=int(env.get("QUEUE_SIZE", 32)))
    parser.add_argument("--output", default=env.get("OUTPUT_CSV", "output/counts_batched.csv"))
    parser.add_argument("--max-frames", type=int, default=int(env.get("MAX_FRAMES", 0)))
    parser.add_argument("--metrics-port", type=int, default=int(env.get("METRICS_PORT", 9102)))
    parser.add_argument(
        "--drift-reference", default=env.get("DRIFT_REFERENCE", "monitoring/drift_reference.json")
    )
    parser.add_argument("--viewer-port", type=int, default=int(env.get("VIEWER_PORT", 0)))
    parser.add_argument("--hls-upstream", default=env.get("HLS_UPSTREAM", ""))
    args = parser.parse_args()
    sources = [url.strip() for url in args.camera_urls.split(",") if url.strip()]
    if not sources:
        sources = [f"{args.rtsp_base}{i}" for i in range(1, args.cameras + 1)]
    return BatchConfig(
        sources=sources,
        inference_addr=args.inference_addr,
        sample_interval_s=args.interval,
        batch_size=args.batch_size,
        max_wait_ms=args.max_wait_ms,
        queue_size=args.queue_size,
        output_csv=args.output,
        max_frames=args.max_frames,
        metrics_port=args.metrics_port,
        drift_reference=args.drift_reference,
        viewer_port=args.viewer_port,
        hls_upstream=args.hls_upstream,
    )


def main() -> None:
    """Run until SIGINT/SIGTERM or ``MAX_FRAMES`` is reached, then print the counters."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    config = parse_args()
    if config.metrics_port:
        start_http_server(config.metrics_port)
        LOG.info("Prometheus metrics on port %d", config.metrics_port)
    board = None
    if config.viewer_port:
        board = LiveBoard([f"cam{i}" for i in range(1, len(config.sources) + 1)])
        viewer.serve(board, config.viewer_port, config.hls_upstream)
    ingestor = BatchedIngestor(config, stop, board)
    ingestor.run()
    s = ingestor.stats
    LOG.info(
        "stopped: %d frames sampled, %d sent in %d batches (%.1f frames/batch), "
        "%d dropped, %d failed, %d reconnects",
        s.sampled,
        s.sent,
        s.batches,
        s.sent / s.batches if s.batches else 0,
        s.dropped,
        s.failed,
        s.reconnects,
    )


if __name__ == "__main__":
    main()
