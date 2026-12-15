"""Prometheus metrics of the batched ingestion service.

Exposed on ``http://<host>:$METRICS_PORT/metrics`` (default 9102). The labels are
the camera ids (cam1..camN) and the project vehicle classes.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

FRAMES_SAMPLED = Counter("caurong_frames_sampled_total", "Frames taken from a camera stream", ["camera"])
FRAMES_DROPPED = Counter(
    "caurong_frames_dropped_total", "Frames dropped because the queue to the server was full", ["camera"]
)
FRAMES_SENT = Counter("caurong_frames_analysed_total", "Frames the inference service answered", ["camera"])
FRAMES_FAILED = Counter("caurong_frames_failed_total", "Frames lost in a failed DetectBatch call", ["camera"])
RECONNECTS = Counter("caurong_camera_reconnects_total", "Failed attempts to open a camera stream", ["camera"])
LAST_FRAME = Gauge(
    "caurong_camera_last_frame_timestamp_seconds", "Unix time of the latest frame sampled", ["camera"]
)
VEHICLES = Gauge(
    "caurong_vehicles_in_zone",
    "Vehicles in the counting zone in the camera's latest analysed frame",
    ["camera", "vehicle_class"],
)
QUEUE_FRAMES = Gauge("caurong_queue_frames", "Frames waiting in the queue to the inference service")
QUEUE_WAIT = Histogram(
    "caurong_queue_wait_seconds",
    "Time a frame waited in the queue before its batch left",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
ROUND_TRIP = Histogram(
    "caurong_batch_round_trip_seconds",
    "Time from sending a batch to receiving the counts",
    buckets=(0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20, 30),
)
BATCH_FRAMES = Histogram(
    "caurong_batch_frames", "Frames per batch sent by the ingestion", buckets=(1, 2, 3, 4, 5, 6, 7, 8, 12, 16)
)
IMAGE_FEATURE = Gauge(
    "caurong_image_feature",
    "Brightness, contrast and sharpness of the camera's latest frame",
    ["camera", "feature"],
)
DRIFT_ZSCORE = Gauge(
    "caurong_image_drift_zscore",
    "Distance of the latest frame's feature from the reference frames, in standard deviations",
    ["camera", "feature"],
)
