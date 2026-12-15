"""Live viewer for the demo: the cameras' video next to what the model saw in them.

The batched ingestion already holds, in memory, the latest frame it analysed for each camera
and the detections the inference service returned. This module keeps one such frame per camera
(``LiveBoard``) and serves, on ``VIEWER_PORT`` (default 8080, 0 = off):

* ``/``                  the page (``viewer_static/index.html``)
* ``/api/state``         JSON: per camera, the latest counts, detections, drift and frame time
* ``/frame/<cam>.jpg``   the latest analysed frame with boxes and the counting zone drawn on it
* ``/hls/<path>``        the cameras' live video, proxied from the RTSP server's HLS output
                         (MediaMTX, ``HLS_UPSTREAM``), so the browser needs only this one port

Frames are never written to disk: the board keeps one JPEG per camera in memory and replaces it
on every analysed frame, so the privacy guarantee of the project still holds.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

LOG = logging.getLogger("viewer")
STATIC = Path(__file__).with_name("viewer_static")

#: Counting zone on the 1290x725 frame. Same polygon as ``inference_service.detector.ROI_POLYGON``
#: (a test keeps the two equal); copied because the ingestion image does not ship the detector.
ROI_POLYGON: list[tuple[int, int]] = [
    (535, 95),
    (700, 95),
    (700, 175),
    (650, 230),
    (635, 300),
    (620, 420),
    (650, 490),
    (690, 520),
    (690, 575),
    (300, 575),
    (265, 470),
    (300, 390),
    (380, 330),
    (450, 250),
    (515, 160),
]

#: BGR colours: cars green, motorbikes red, buses and trucks blue, counting zone yellow.
COLOURS = {"car": (60, 200, 60), "motorbike": (40, 40, 230), "bus": (230, 140, 40), "truck": (230, 140, 40)}
ZONE_COLOUR = (0, 200, 255)
DRIFT_LIMIT = 3.0


@dataclass
class CameraView:
    """What the board knows about one camera."""

    jpeg: bytes = b""
    detections: list[dict] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    captured_at: float = 0.0
    analysed_at: float = 0.0
    drift: dict[str, float] = field(default_factory=dict)
    error: str = ""
    annotated: bytes = b""


class LiveBoard:
    """Thread-safe store of each camera's latest analysed frame, detections and drift."""

    def __init__(self, cameras: list[str]) -> None:
        """Start with an empty view for every camera id."""
        self.lock = threading.Lock()
        self.views = {camera: CameraView() for camera in cameras}

    def observe_drift(self, camera: str, zscores: dict[str, float]) -> None:
        """Record the drift z-scores of the camera's latest sampled frame."""
        with self.lock:
            self.views.setdefault(camera, CameraView()).drift = dict(zscores)

    def update(self, camera: str, jpeg: bytes, captured_at: float, result) -> None:
        """Keep the analysed frame and the inference result (a ``DetectResponse``) for the camera."""
        detections = [
            {
                "class_name": d.class_name,
                "confidence": round(float(d.confidence), 3),
                "box": [round(d.box.x1), round(d.box.y1), round(d.box.x2), round(d.box.y2)],
                "in_roi": bool(d.in_roi),
            }
            for d in result.detections
        ]
        with self.lock:
            view = self.views.setdefault(camera, CameraView())
            view.jpeg, view.captured_at, view.analysed_at = jpeg, captured_at, time.time()
            view.detections, view.counts = detections, dict(result.roi_counts)
            view.error, view.annotated = result.error, b""

    def state(self) -> dict:
        """Return a JSON-ready summary of every camera."""
        with self.lock:
            cameras = []
            for camera, view in self.views.items():
                worst = max(view.drift.items(), key=lambda kv: abs(kv[1]), default=("", 0.0))
                cameras.append(
                    {
                        "camera": camera,
                        "counts": view.counts,
                        "total": sum(view.counts.get(c, 0) for c in ("car", "motorbike", "bus", "truck")),
                        "captured_at": view.captured_at,
                        "analysed_at": view.analysed_at,
                        "has_frame": bool(view.jpeg),
                        "detections": view.detections,
                        "drift": {k: round(v, 2) for k, v in view.drift.items()},
                        "drift_max": round(abs(worst[1]), 2),
                        "drift_feature": worst[0],
                        "drift_alert": abs(worst[1]) > DRIFT_LIMIT,
                        "error": view.error,
                    }
                )
        return {"now": time.time(), "drift_limit": DRIFT_LIMIT, "cameras": cameras}

    def annotated_frame(self, camera: str) -> bytes | None:
        """Return the latest analysed frame as JPEG, with the zone and boxes drawn (cached)."""
        with self.lock:
            view = self.views.get(camera)
            if view is None or not view.jpeg:
                return None
            if view.annotated:
                return view.annotated
            jpeg, detections = view.jpeg, list(view.detections)
        image = draw(jpeg, detections)
        with self.lock:
            if self.views[camera].jpeg is jpeg:
                self.views[camera].annotated = image
        return image


def draw(jpeg: bytes, detections: list[dict]) -> bytes:
    """Decode a frame, draw the counting zone and the boxes, and encode it again (in memory)."""
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jpeg
    zone = np.array(ROI_POLYGON, np.int32)
    if frame.shape[1] != 1290:
        zone = (zone * frame.shape[1] / 1290).astype(np.int32)
    cv2.polylines(frame, [zone], True, ZONE_COLOUR, 2, cv2.LINE_AA)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        colour = COLOURS.get(d["class_name"], (200, 200, 200))
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2 if d["in_roi"] else 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return encoded.tobytes() if ok else jpeg


def make_handler(board: LiveBoard, hls_upstream: str):
    """Build the request handler class bound to a board and an HLS upstream."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "caurong-viewer"

        def log_message(self, fmt: str, *args) -> None:  # noqa: D401 - quiet access log
            """Keep the access log at debug level."""
            LOG.debug(fmt, *args)

        def _send(self, status: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            """Route the page, the state, the frames and the HLS proxy."""
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send(200, json.dumps(board.state()).encode(), "application/json")
            elif path.startswith("/frame/") and path.endswith(".jpg"):
                image = board.annotated_frame(path[len("/frame/") : -len(".jpg")])
                if image is None:
                    self._send(404, b"no frame yet", "text/plain")
                else:
                    self._send(200, image, "image/jpeg")
            elif path.startswith("/hls/") and hls_upstream:
                self._proxy(hls_upstream + self.path[len("/hls") :])
            elif path == "/healthz":
                self._send(200, b"ok", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def _proxy(self, url: str) -> None:
            try:
                with urllib.request.urlopen(url, timeout=10) as reply:  # noqa: S310 - fixed upstream
                    body = reply.read()
                    content_type = reply.headers.get("Content-Type", "application/octet-stream")
                    self._send(200, body, content_type)
            except urllib.error.HTTPError as error:
                self._send(error.code, b"", "text/plain")
            except (urllib.error.URLError, TimeoutError):
                self._send(502, b"camera stream unavailable", "text/plain")

    return Handler


def serve(board: LiveBoard, port: int, hls_upstream: str = "") -> ThreadingHTTPServer:
    """Start the viewer in a daemon thread and return the server."""
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(board, hls_upstream.rstrip("/")))  # noqa: S104
    threading.Thread(target=server.serve_forever, name="viewer", daemon=True).start()
    LOG.info("live viewer on port %d (HLS from %s)", port, hls_upstream or "none")
    return server
