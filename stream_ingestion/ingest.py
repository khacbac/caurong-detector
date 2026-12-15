"""StreamIngestion service: reads an IP camera stream and sends frames to the detector.

The service keeps the RTSP connection drained (``grab`` on every frame so the
decoder never falls behind), and every ``SAMPLE_INTERVAL_S`` seconds it decodes
the latest frame, downsamples it to the model's reference size, compresses it to
JPEG and sends it to the inference service over gRPC. Each answer is appended to
a CSV file (one row per frame, vehicle counts inside the counting zone).

If the camera drops, the stream is reopened with exponential backoff; if the
inference service is unreachable, the frame is skipped and the call retried on
the next sample, so neither failure stops the service.

Configuration (environment variables, or the matching ``--flags``):

======================  ===================================  ==============================
Variable                Default                              Meaning
======================  ===================================  ==============================
RTSP_URL                rtsp://localhost:8554/caurong         Camera stream, or a video file
INFERENCE_ADDR          localhost:50051                       gRPC address of the detector
CAMERA_ID               tay-cau-rong                          Name sent with each frame
SAMPLE_INTERVAL_S       15                                    Seconds between analysed frames
FRAME_WIDTH/HEIGHT      1290 / 725                            Size sent to the detector
JPEG_QUALITY            85                                    JPEG quality (1-100)
OUTPUT_CSV              output/counts.csv                     Where results are appended
MAX_FRAMES              0                                     Stop after N frames (0 = never)
======================  ===================================  ==============================

Run with ``python -m stream_ingestion.ingest``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import grpc
import numpy as np

from protos import detector_pb2, detector_pb2_grpc

LOG = logging.getLogger("stream_ingestion")

# RTSP over TCP (UDP packets are often dropped across Docker networks) and a 5 s socket
# timeout so a dead camera fails fast instead of blocking the read forever.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")
CSV_FIELDS = [
    "captured_at",
    "camera_id",
    "frame_id",
    "car",
    "motorbike",
    "bus",
    "truck",
    "detections",
    "inference_ms",
    "round_trip_ms",
    "jpeg_kb",
]


@dataclass
class IngestConfig:
    """Settings for one camera stream."""

    source: str = "rtsp://localhost:8554/caurong"
    inference_addr: str = "localhost:50051"
    camera_id: str = "tay-cau-rong"
    sample_interval_s: float = 15.0
    frame_size: tuple[int, int] = (1290, 725)
    jpeg_quality: int = 85
    output_csv: str = "output/counts.csv"
    max_frames: int = 0
    rpc_timeout_s: float = 30.0
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 30.0
    max_reconnects: int = 0  # 0 = keep trying forever


def encode_frame(frame: np.ndarray, size: tuple[int, int], quality: int) -> bytes:
    """Downsample a BGR frame to ``size`` and compress it to JPEG bytes."""
    if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buffer.tobytes()


def backoff_delays(initial: float, maximum: float) -> Callable[[], float]:
    """Return a function giving 1x, 2x, 4x ... the initial delay, capped at ``maximum``."""
    state = {"delay": initial}

    def next_delay() -> float:
        delay = state["delay"]
        state["delay"] = min(delay * 2, maximum)
        return delay

    return next_delay


class StreamIngestor:
    """Reads one camera, sends sampled frames for detection and records the answers."""

    def __init__(self, config: IngestConfig, stop_event: threading.Event | None = None) -> None:
        """Prepare the gRPC channel; the camera is opened in :meth:`run`."""
        self.config = config
        self.stop_event = stop_event or threading.Event()
        self.channel = grpc.insecure_channel(
            config.inference_addr,
            options=[("grpc.max_send_message_length", 10 * 1024 * 1024)],
        )
        self.stub = detector_pb2_grpc.VehicleDetectorStub(self.channel)
        self.frames_sent = 0
        self.frames_failed = 0
        self.reconnects = 0

    def open_stream(self) -> cv2.VideoCapture | None:
        """Open the camera, retrying with exponential backoff until it works or we stop."""
        next_delay = backoff_delays(self.config.reconnect_initial_s, self.config.reconnect_max_s)
        attempts = 0
        while not self.stop_event.is_set():
            capture = cv2.VideoCapture(self.config.source, cv2.CAP_FFMPEG)
            if capture.isOpened():
                LOG.info("connected to %s", self.config.source)
                return capture
            capture.release()
            attempts += 1
            self.reconnects += 1
            if self.config.max_reconnects and attempts >= self.config.max_reconnects:
                LOG.error("giving up on %s after %d attempts", self.config.source, attempts)
                return None
            delay = next_delay()
            LOG.warning("cannot open %s, retrying in %.0f s", self.config.source, delay)
            self.stop_event.wait(delay)
        return None

    def send(self, jpeg: bytes, frame_id: int, captured_at: float) -> detector_pb2.DetectResponse | None:
        """Send one frame; return ``None`` (and keep running) if the call fails."""
        request = detector_pb2.DetectRequest(
            image=jpeg, camera_id=self.config.camera_id, frame_id=frame_id, captured_at=captured_at
        )
        try:
            return self.stub.Detect(request, timeout=self.config.rpc_timeout_s)
        except grpc.RpcError as error:
            self.frames_failed += 1
            LOG.warning("frame %d not analysed: %s %s", frame_id, error.code().name, error.details())
            return None

    def _write(
        self,
        writer: csv.DictWriter,
        response: detector_pb2.DetectResponse,
        captured_at: float,
        round_trip_ms: float,
        jpeg_kb: float,
    ) -> None:
        """Append one result row."""
        counts = dict(response.roi_counts)
        writer.writerow(
            {
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(captured_at)),
                "camera_id": response.camera_id,
                "frame_id": response.frame_id,
                "car": counts.get("car", 0),
                "motorbike": counts.get("motorbike", 0),
                "bus": counts.get("bus", 0),
                "truck": counts.get("truck", 0),
                "detections": len(response.detections),
                "inference_ms": round(response.inference_ms, 1),
                "round_trip_ms": round(round_trip_ms, 1),
                "jpeg_kb": round(jpeg_kb, 1),
            }
        )

    def run(self) -> None:
        """Read, sample, send and record frames, reconnecting when the stream drops."""
        output = Path(self.config.output_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        new_file = not output.exists() or output.stat().st_size == 0
        with output.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if new_file:
                writer.writeheader()
            frame_id = 0
            while not self.stop_event.is_set():
                capture = self.open_stream()
                if capture is None:
                    return
                last_sample = 0.0
                while not self.stop_event.is_set():
                    if not capture.grab():
                        LOG.warning("stream %s dropped, reconnecting", self.config.source)
                        break
                    now = time.time()
                    if now - last_sample < self.config.sample_interval_s:
                        continue
                    ok, frame = capture.retrieve()
                    if not ok or frame is None:
                        continue
                    last_sample = now
                    frame_id += 1
                    jpeg = encode_frame(frame, self.config.frame_size, self.config.jpeg_quality)
                    start = time.perf_counter()
                    response = self.send(jpeg, frame_id, now)
                    if response is not None:
                        self.frames_sent += 1
                        self._write(
                            writer, response, now, (time.perf_counter() - start) * 1000, len(jpeg) / 1024
                        )
                        handle.flush()
                        LOG.info("frame %d: %s", frame_id, dict(response.roi_counts))
                    if self.config.max_frames and frame_id >= self.config.max_frames:
                        self.stop_event.set()
                capture.release()
        self.channel.close()


def parse_args() -> IngestConfig:
    """Build the configuration from environment variables, overridden by flags."""
    env = os.environ
    parser = argparse.ArgumentParser(description="Send sampled camera frames to the vehicle detector.")
    parser.add_argument("--source", default=env.get("RTSP_URL", IngestConfig.source))
    parser.add_argument("--inference-addr", default=env.get("INFERENCE_ADDR", IngestConfig.inference_addr))
    parser.add_argument("--camera-id", default=env.get("CAMERA_ID", IngestConfig.camera_id))
    parser.add_argument("--interval", type=float, default=float(env.get("SAMPLE_INTERVAL_S", 15)))
    parser.add_argument("--width", type=int, default=int(env.get("FRAME_WIDTH", 1290)))
    parser.add_argument("--height", type=int, default=int(env.get("FRAME_HEIGHT", 725)))
    parser.add_argument("--jpeg-quality", type=int, default=int(env.get("JPEG_QUALITY", 85)))
    parser.add_argument("--output", default=env.get("OUTPUT_CSV", IngestConfig.output_csv))
    parser.add_argument("--max-frames", type=int, default=int(env.get("MAX_FRAMES", 0)))
    args = parser.parse_args()
    return IngestConfig(
        source=args.source,
        inference_addr=args.inference_addr,
        camera_id=args.camera_id,
        sample_interval_s=args.interval,
        frame_size=(args.width, args.height),
        jpeg_quality=args.jpeg_quality,
        output_csv=args.output,
        max_frames=args.max_frames,
    )


def main() -> None:
    """Run the ingestor until SIGINT/SIGTERM or ``MAX_FRAMES`` is reached."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    ingestor = StreamIngestor(parse_args(), stop)
    ingestor.run()
    LOG.info(
        "stopped: %d frames analysed, %d failed, %d reconnects",
        ingestor.frames_sent,
        ingestor.frames_failed,
        ingestor.reconnects,
    )


if __name__ == "__main__":
    main()
