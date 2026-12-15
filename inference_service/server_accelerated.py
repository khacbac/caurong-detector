"""Batched gRPC server on the fastest available runtime (Lab 2).

Same service and port as ``server.py`` (Detect, StreamDetect, HealthCheck keep
working), plus ``DetectBatch``: up to ``MAX_BATCH_FRAMES`` frames, typically one
per camera, go through the model in a single call.

Batch validation:

* an empty batch, a batch over the limit or a confidence outside [0, 1) is
  rejected as a whole with ``INVALID_ARGUMENT``;
* a frame that does not decode does not fail the batch: its result carries an
  ``error`` message and the other frames are processed normally;
* a model failure returns ``INTERNAL``.

Environment: ``ENGINE`` (``auto`` or a runtime name), ``MODELS_DIR``,
``MAX_BATCH_FRAMES`` (8), ``CLASS_CONFIDENCE``, ``GRPC_PORT`` (50051),
``GRPC_MAX_WORKERS`` (4), ``MAX_MESSAGE_MB`` (64), ``METRICS_PORT`` (9101; 0 turns
the Prometheus endpoint off, see ``inference_service/metrics.py``).

Run with ``python -m inference_service.server_accelerated``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from concurrent import futures

import grpc
from prometheus_client import start_http_server

from inference_service import metrics
from inference_service.detector import CLASS_NAMES, InvalidImageError, decode_image
from inference_service.detector_accelerated import AcceleratedVehicleDetector, from_environment
from inference_service.server import VehicleDetectorServicer
from protos import detector_pb2, detector_pb2_grpc

LOG = logging.getLogger("inference_service.accelerated")


def _fill_response(response: detector_pb2.DetectResponse, result) -> None:
    """Copy one :class:`DetectionResult` into a protobuf response."""
    response.image_width = result.width
    response.image_height = result.height
    response.inference_ms = result.inference_ms
    for det in result.detections:
        x1, y1, x2, y2 = det.box
        response.detections.add(
            class_name=det.class_name,
            class_id=det.class_id,
            confidence=det.confidence,
            box=detector_pb2.BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            in_roi=det.in_roi,
        )
    response.roi_counts.update(result.roi_counts)


class AcceleratedServicer(VehicleDetectorServicer):
    """Adds DetectBatch and engine details to the Lab 1 servicer."""

    detector: AcceleratedVehicleDetector

    def DetectBatch(
        self, request: detector_pb2.DetectBatchRequest, context: grpc.ServicerContext
    ) -> detector_pb2.DetectBatchResponse:
        """Validate the batch, decode every frame and run the valid ones together."""
        with metrics.track("DetectBatch", context):
            return self._detect_batch(request, context)

    def _detect_batch(
        self, request: detector_pb2.DetectBatchRequest, context: grpc.ServicerContext
    ) -> detector_pb2.DetectBatchResponse:
        frames = list(request.frames)
        if not frames:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "empty batch")
        if len(frames) > self.detector.max_batch_frames:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"batch of {len(frames)} frames exceeds the limit of {self.detector.max_batch_frames}",
            )
        if not 0.0 <= request.confidence < 1.0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "confidence must be in [0, 1)")
        metrics.BATCH_FRAMES.observe(len(frames))

        reply = detector_pb2.DetectBatchResponse(engine=self.detector.engine.name)
        images, slots = [], []
        for frame in frames:
            item = reply.results.add(camera_id=frame.camera_id, frame_id=frame.frame_id)
            try:
                images.append(decode_image(frame.image))
                slots.append(item)
            except InvalidImageError as error:
                item.error = str(error)
                metrics.FRAMES.labels("invalid").inc()
                LOG.warning("batch frame %s/%s rejected: %s", frame.camera_id, frame.frame_id, error)

        if images:
            start = time.perf_counter()
            try:
                with self._lock:
                    results = self.detector.detect_batch(images, confidence=request.confidence or None)
            except Exception:  # noqa: BLE001 - any model failure becomes an INTERNAL status
                LOG.exception("batch inference failed")
                context.abort(grpc.StatusCode.INTERNAL, "inference failed")
            reply.batch_inference_ms = (time.perf_counter() - start) * 1000
            for item, result in zip(slots, results, strict=True):
                _fill_response(item, result)
            metrics.FRAMES.labels("ok").inc(len(images))
            metrics.observe_detections(results)
        reply.frames_processed = len(images)
        LOG.info(
            "batch of %d frames (%d valid) on %s in %.0f ms",
            len(frames),
            len(images),
            reply.engine,
            reply.batch_inference_ms,
        )
        return reply

    def HealthCheck(
        self, request: detector_pb2.HealthCheckRequest, context: grpc.ServicerContext
    ) -> detector_pb2.HealthCheckResponse:
        """Report the runtime in use and the batch limit."""
        return detector_pb2.HealthCheckResponse(
            ready=True,
            model_path=str(self.detector.engine.path),
            device=str(self.detector.device),
            classes=list(CLASS_NAMES),
            engine=self.detector.engine.name,
            max_batch_frames=self.detector.max_batch_frames,
        )


def build_server(
    detector: AcceleratedVehicleDetector, port: int, max_workers: int = 4, max_message_mb: int = 64
) -> grpc.Server:
    """Create (but do not start) the batched server; 8 JPEG frames need about 1.5 MB."""
    limit = max_message_mb * 1024 * 1024
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[("grpc.max_receive_message_length", limit), ("grpc.max_send_message_length", limit)],
    )
    detector_pb2_grpc.add_VehicleDetectorServicer_to_server(AcceleratedServicer(detector), server)
    server.add_insecure_port(f"[::]:{port}")
    return server


def main() -> None:
    """Load the fastest engine, serve until SIGINT/SIGTERM, then drain."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    port = int(os.getenv("GRPC_PORT", "50051"))
    detector = from_environment()
    metrics.MODEL.info({"engine": detector.engine.name, "path": str(detector.engine.path)})
    metrics_port = int(os.getenv("METRICS_PORT", "9101"))
    if metrics_port:
        start_http_server(metrics_port)
        LOG.info("Prometheus metrics on port %d", metrics_port)
    server = build_server(
        detector, port, int(os.getenv("GRPC_MAX_WORKERS", "4")), int(os.getenv("MAX_MESSAGE_MB", "64"))
    )
    server.start()
    LOG.info(
        "accelerated VehicleDetector on port %d (engine=%s, max batch=%d frames)",
        port,
        detector.engine.name,
        detector.max_batch_frames,
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    LOG.info("shutting down")
    server.stop(grace=5).wait()


if __name__ == "__main__":
    main()
