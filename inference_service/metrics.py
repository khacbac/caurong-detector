"""Prometheus metrics of the inference service.

Exposed on ``http://<host>:$METRICS_PORT/metrics`` (default 9101) when the server
starts. Every name starts with ``caurong_`` so the dashboards can tell them
apart from the Python and process metrics the client library adds by itself.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

import grpc
from prometheus_client import Counter, Histogram, Info

REQUESTS = Counter(
    "caurong_inference_requests_total",
    "gRPC calls answered by the inference service, by method and status code",
    ["method", "code"],
)
REQUEST_SECONDS = Histogram(
    "caurong_inference_request_seconds",
    "Time to answer one gRPC call, from request to reply",
    ["method"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20),
)
BATCH_FRAMES = Histogram(
    "caurong_inference_batch_frames",
    "Frames received per DetectBatch call",
    buckets=(1, 2, 3, 4, 5, 6, 7, 8, 12, 16),
)
FRAMES = Counter(
    "caurong_inference_frames_total",
    "Frames received in DetectBatch, by result (ok or invalid image)",
    ["result"],
)
CONFIDENCE = Histogram(
    "caurong_detection_confidence",
    "Confidence of each detection counted in the zone; a falling mean hints at model drift",
    ["vehicle_class"],
    buckets=(0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
)
MODEL = Info("caurong_model", "Model file and runtime the inference service is using")


@contextmanager
def track(method: str, context: grpc.ServicerContext) -> Iterator[None]:
    """Time one gRPC call and count it under the status code it ends with.

    ``context.abort`` raises, so the code of a rejected call is read from the context.
    """
    start = time.perf_counter()
    try:
        yield
    except BaseException:
        code = context.code() or grpc.StatusCode.UNKNOWN
        REQUESTS.labels(method, code.name).inc()
        raise
    else:
        REQUESTS.labels(method, "OK").inc()
    finally:
        REQUEST_SECONDS.labels(method).observe(time.perf_counter() - start)


def observe_detections(results) -> None:
    """Record the confidence of every detection that was counted in the zone."""
    for result in results:
        for det in result.detections:
            if det.in_roi:
                CONFIDENCE.labels(det.class_name).observe(det.confidence)
