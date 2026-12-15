"""gRPC server exposing the YOLO26 vehicle detector on port 50051.

Configuration comes from environment variables:

==================  ===========================  ==================================
Variable            Default                      Meaning
==================  ===========================  ==================================
MODEL_PATH          models/best.pt               Fine-tuned weights to load
DEVICE              cpu                          ``cpu`` or a CUDA index such as ``0``
CLASS_CONFIDENCE    car=0.45,motorbike=0.25,...  Score threshold per class
GRPC_PORT           50051                        Listening port
GRPC_MAX_WORKERS    4                            Thread pool size
MAX_MESSAGE_MB      10                           Largest accepted request
==================  ===========================  ==================================

Run with ``python -m inference_service.server``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
from collections.abc import Iterator
from concurrent import futures

import grpc

from inference_service.detector import (
    CLASS_NAMES,
    InvalidImageError,
    VehicleDetector,
    decode_image,
    parse_class_confidence,
)
from protos import detector_pb2, detector_pb2_grpc

LOG = logging.getLogger("inference_service")


class VehicleDetectorServicer(detector_pb2_grpc.VehicleDetectorServicer):
    """Implements the VehicleDetector service on top of :class:`VehicleDetector`."""

    def __init__(self, detector: VehicleDetector) -> None:
        """Keep a reference to the loaded detector, shared by every request."""
        self.detector = detector
        # Ultralytics models are not guaranteed to be thread-safe: serialise predictions.
        self._lock = threading.Lock()

    def _run(
        self, request: detector_pb2.DetectRequest, context: grpc.ServicerContext
    ) -> detector_pb2.DetectResponse:
        """Validate one request, run the model and build the response."""
        try:
            image = decode_image(request.image)
        except InvalidImageError as error:
            LOG.warning("rejected frame %s/%s: %s", request.camera_id, request.frame_id, error)
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        if not 0.0 <= request.confidence < 1.0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "confidence must be in [0, 1)")
        try:
            with self._lock:
                result = self.detector.detect(image, confidence=request.confidence or None)
        except Exception:  # noqa: BLE001 - any model failure becomes an INTERNAL status
            LOG.exception("inference failed for frame %s/%s", request.camera_id, request.frame_id)
            context.abort(grpc.StatusCode.INTERNAL, "inference failed")

        response = detector_pb2.DetectResponse(
            camera_id=request.camera_id,
            frame_id=request.frame_id,
            image_width=result.width,
            image_height=result.height,
            inference_ms=result.inference_ms,
        )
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
        LOG.info(
            "camera=%s frame=%s detections=%d roi=%s %.0f ms",
            request.camera_id,
            request.frame_id,
            len(result.detections),
            result.roi_counts,
            result.inference_ms,
        )
        return response

    def Detect(
        self,
        request: detector_pb2.DetectRequest,
        context: grpc.ServicerContext,
    ) -> detector_pb2.DetectResponse:
        """Unary detection on one frame."""
        return self._run(request, context)

    def StreamDetect(
        self,
        request_iterator: Iterator[detector_pb2.DetectRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[detector_pb2.DetectResponse]:
        """Bidirectional stream: one response per incoming frame, in order."""
        for request in request_iterator:
            yield self._run(request, context)

    def HealthCheck(
        self,
        request: detector_pb2.HealthCheckRequest,
        context: grpc.ServicerContext,
    ) -> detector_pb2.HealthCheckResponse:
        """Report the loaded model and the classes it returns."""
        return detector_pb2.HealthCheckResponse(
            ready=True,
            model_path=self.detector.model_path,
            device=str(self.detector.device),
            classes=list(CLASS_NAMES),
        )


def build_server(
    detector: VehicleDetector, port: int, max_workers: int = 4, max_message_mb: int = 10
) -> grpc.Server:
    """Create (but do not start) a gRPC server bound to ``port`` on all interfaces."""
    limit = max_message_mb * 1024 * 1024
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[("grpc.max_receive_message_length", limit), ("grpc.max_send_message_length", limit)],
    )
    detector_pb2_grpc.add_VehicleDetectorServicer_to_server(VehicleDetectorServicer(detector), server)
    server.add_insecure_port(f"[::]:{port}")
    return server


def main() -> None:
    """Load the model, serve until SIGINT/SIGTERM, then drain in-flight calls."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    port = int(os.getenv("GRPC_PORT", "50051"))
    detector = VehicleDetector(
        model_path=os.getenv("MODEL_PATH", "models/best.pt"),
        device=os.getenv("DEVICE", "cpu"),
        class_confidence=parse_class_confidence(os.getenv("CLASS_CONFIDENCE", "")),
    )
    server = build_server(
        detector, port, int(os.getenv("GRPC_MAX_WORKERS", "4")), int(os.getenv("MAX_MESSAGE_MB", "10"))
    )
    server.start()
    LOG.info(
        "VehicleDetector listening on port %d (model=%s, device=%s)",
        port,
        detector.model_path,
        detector.device,
    )

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    LOG.info("shutting down")
    server.stop(grace=5).wait()


if __name__ == "__main__":
    main()
