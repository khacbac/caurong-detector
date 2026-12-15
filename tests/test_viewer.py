"""Tests for the live viewer of the demo (stream_ingestion.viewer)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from stream_ingestion import viewer


def _result(counts=None, error=""):
    """Build a stand-in for a DetectResponse with one car inside the zone and one motorbike outside."""
    box = SimpleNamespace(x1=400, y1=300, x2=430, y2=320)
    bike = SimpleNamespace(x1=100, y1=100, x2=106, y2=112)
    return SimpleNamespace(
        detections=[
            SimpleNamespace(class_name="car", confidence=0.9, box=box, in_roi=True),
            SimpleNamespace(class_name="motorbike", confidence=0.4, box=bike, in_roi=False),
        ],
        roi_counts=counts if counts is not None else {"car": 1, "motorbike": 0, "bus": 0, "truck": 0},
        error=error,
    )


def _jpeg(width=1290, height=725, value=90):
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), value, np.uint8))
    assert ok
    return data.tobytes()


def test_viewer_zone_matches_detector():
    """The polygon drawn on the page is the one the detector counts in."""
    detector = pytest.importorskip("inference_service.detector")
    assert viewer.ROI_POLYGON == [tuple(p) for p in detector.ROI_POLYGON]


def test_board_state_and_drift_alert():
    """The board reports counts, detections and a drift alert above |z| = 3."""
    board = viewer.LiveBoard(["cam1", "cam2"])
    board.update("cam1", _jpeg(), 1000.0, _result())
    board.observe_drift("cam1", {"brightness": -0.4, "contrast": 0.2})
    board.observe_drift("cam2", {"brightness": -14.9, "contrast": 2.0})
    state = {c["camera"]: c for c in board.state()["cameras"]}
    assert state["cam1"]["counts"]["car"] == 1 and state["cam1"]["total"] == 1
    assert state["cam1"]["has_frame"] and not state["cam1"]["drift_alert"]
    assert state["cam1"]["detections"][0]["box"] == [400, 300, 430, 320]
    assert state["cam2"]["drift_alert"] and state["cam2"]["drift_feature"] == "brightness"
    assert state["cam2"]["drift_max"] == pytest.approx(14.9)
    assert not state["cam2"]["has_frame"]


def test_annotated_frame_draws_zone_and_boxes():
    """The served frame differs from the analysed one where the zone and the boxes are drawn."""
    board = viewer.LiveBoard(["cam1"])
    assert board.annotated_frame("cam1") is None
    raw = _jpeg()
    board.update("cam1", raw, 1.0, _result())
    image = board.annotated_frame("cam1")
    frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    plain = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape == plain.shape
    assert np.abs(frame[300, 400].astype(int) - plain[300, 400].astype(int)).sum() > 60  # box edge
    assert board.annotated_frame("cam1") is image  # cached until the next frame


class _FakeHls(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/cam1/index.m3u8"):
            body = b"#EXTM3U\n"
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.apple.mpegurl")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def served_board():
    """Run a board behind a viewer, with a fake HLS upstream."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHls)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    board = viewer.LiveBoard(["cam1"])
    server = viewer.serve(board, 0, f"http://127.0.0.1:{upstream.server_address[1]}")
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield board, base
    server.shutdown()
    upstream.shutdown()


def _get(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as reply:
        return reply.status, reply.headers.get("Content-Type"), reply.read()


def test_viewer_http_routes(served_board):
    """Page, state, frame and HLS proxy answer; unknown camera frames and paths are 404."""
    board, base = served_board
    status, kind, body = _get(base + "/")
    assert status == 200 and "text/html" in kind and "Tây Cầu Rồng".encode() in body
    with pytest.raises(urllib.error.HTTPError) as missing:
        _get(base + "/frame/cam1.jpg")
    assert missing.value.code == 404
    board.update("cam1", _jpeg(), 5.0, _result())
    status, kind, body = _get(base + "/frame/cam1.jpg")
    assert status == 200 and kind == "image/jpeg" and body[:2] == b"\xff\xd8"
    status, _, body = _get(base + "/api/state")
    assert json.loads(body)["cameras"][0]["counts"]["car"] == 1
    status, kind, body = _get(base + "/hls/cam1/index.m3u8")
    assert status == 200 and body.startswith(b"#EXTM3U") and "mpegurl" in kind
    with pytest.raises(urllib.error.HTTPError) as gone:
        _get(base + "/hls/cam9/index.m3u8")
    assert gone.value.code == 404


def test_compose_wires_viewer_and_live_video():
    """The demo stack serves the viewer, feeds it HLS and replays the real footage."""
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    stack = yaml.safe_load((root / "docker-compose.accelerated.yml").read_text())["services"]
    ingestion = stack["ingestion"]["environment"]
    assert ingestion["VIEWER_PORT"] == "8080" and ingestion["HLS_UPSTREAM"] == "http://rtsp-server:8888"
    assert stack["cameras"]["environment"]["VIDEO"] == "/media/caurong_live.mp4"
    assert (root / "simulator" / "media" / "caurong_live.mp4").exists()
    assert stack["ingestion"]["depends_on"]["cameras"]["condition"] == "service_healthy"


def test_grafana_links_to_viewer_and_codespaces_rewrite():
    """The dashboard links to the viewer; demo/start.sh rewrites that link for Codespaces."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    dashboard = json.loads((root / "monitoring" / "grafana" / "dashboards" / "caurong.json").read_text())
    link = next(item for item in dashboard["links"] if item["title"] == "Xem camera trực tiếp")
    assert link["url"] == "http://localhost:8080/" and link["targetBlank"]
    start = (root / "demo" / "start.sh").read_text()
    assert "s#http://localhost:8080/#" in start and "GRAFANA_DASHBOARDS_DIR" in start
    compose = (root / "docker-compose.accelerated.yml").read_text()
    assert "${GRAFANA_DASHBOARDS_DIR:-./monitoring/grafana/dashboards}" in compose
    page = (root / "stream_ingestion" / "viewer_static" / "index.html").read_text()
    assert 'id="grafana-link"' in page and "-3000." in page
