"""Benchmark latency and throughput against batch size for every runtime (Lab 2).

For each available runtime (PyTorch and the exports in ``models/accelerated/``)
and each batch size, the script sends batches of real camera frames
(``data/eval/frames/``, 4 tiles per frame) and records:

* latency of one batch (mean, p50, p95), in milliseconds;
* throughput in frames per second (and in tiles per second);
* whether 8 cameras sampled every 15 s can be served in real time.

Each runtime runs in its own process so that memory is freed between runtimes
(32 tiles of 640x640 in FP16 on ONNX Runtime need several GB).

``--grpc`` adds an end-to-end run through ``server_accelerated`` on a local port
(JPEG transport, decoding and the DetectBatch RPC included).

Results go to ``runs/benchmark/``: ``benchmark.csv``, ``benchmark.md`` (the
table pasted into the README), ``fps_vs_batch.png`` and ``environment.json``.

Example:
    python scripts/benchmark.py --batches 1 2 4 8 --repeats 5 --grpc

"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference_service.detector_accelerated import (  # noqa: E402
    AcceleratedVehicleDetector,
    engine_candidates,
    select_engine,
)

OUT = ROOT / "runs" / "benchmark"
CAMERAS, SAMPLE_INTERVAL_S = 8, 15.0
REALTIME_FPS = CAMERAS / SAMPLE_INTERVAL_S


def load_frames() -> list[bytes]:
    """Read the evaluation frames as JPEG bytes."""
    return [p.read_bytes() for p in sorted((ROOT / "data" / "eval" / "frames").glob("*.jpg"))]


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile of a small sample."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q / 100 * (len(ordered) - 1)))]


def time_calls(call, batch: int, repeats: int) -> dict[str, float]:
    """Time ``repeats`` calls after one warm-up call; return latency and throughput."""
    call()
    latencies = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        latencies.append((time.perf_counter() - start) * 1000)
    mean = statistics.mean(latencies)
    return {
        "latency_ms_mean": round(mean, 1),
        "latency_ms_p50": round(percentile(latencies, 50), 1),
        "latency_ms_p95": round(percentile(latencies, 95), 1),
        "ms_per_frame": round(mean / batch, 1),
        "fps": round(batch / (mean / 1000), 2),
        "tiles_per_s": round(4 * batch / (mean / 1000), 1),
    }


def bench_engines(
    names: list[str], batches: list[int], repeats: int, jpegs: list[bytes], part: Path | None = None
) -> list[dict]:
    """Benchmark the detector directly (no network) on each runtime.

    When ``part`` is given, results are saved after every batch size, so the sizes
    measured before a crash (e.g. out of memory) are kept.
    """
    images = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs]
    rows = []
    for name in names:
        detector = AcceleratedVehicleDetector(select_engine(name), max_batch_frames=max(batches))
        for batch in batches:
            frames = [images[i % len(images)] for i in range(batch)]
            stats = time_calls(lambda f=frames, d=detector: d.detect_batch(f), batch, repeats)
            rows.append({"mode": "engine", "engine": name, "batch_frames": batch, **stats})
            if part:
                part.write_text(json.dumps(rows))
            print(
                f"{name:<14} batch {batch:>2}: "
                f"{stats['ms_per_frame']:>7.1f} ms/frame {stats['fps']:>6.2f} fps"
            )
    return rows


def bench_grpc(name: str, batches: list[int], repeats: int, jpegs: list[bytes]) -> list[dict]:
    """Benchmark DetectBatch end to end through a real local gRPC port."""
    import grpc

    from inference_service.server_accelerated import build_server
    from protos import detector_pb2, detector_pb2_grpc

    detector = AcceleratedVehicleDetector(select_engine(name), max_batch_frames=max(batches))
    server = build_server(detector, port=50097)
    server.start()
    channel = grpc.insecure_channel(
        "localhost:50097", options=[("grpc.max_send_message_length", 64 * 1024 * 1024)]
    )
    stub = detector_pb2_grpc.VehicleDetectorStub(channel)
    rows = []
    try:
        for batch in batches:
            request = detector_pb2.DetectBatchRequest(
                frames=[
                    detector_pb2.DetectRequest(
                        image=jpegs[i % len(jpegs)], camera_id=f"cam{i + 1}", frame_id=i
                    )
                    for i in range(batch)
                ]
            )
            stats = time_calls(lambda r=request: stub.DetectBatch(r, timeout=120), batch, repeats)
            rows.append({"mode": "grpc", "engine": name, "batch_frames": batch, **stats})
            print(
                f"grpc {name:<9} batch {batch:>2}: "
                f"{stats['ms_per_frame']:>7.1f} ms/frame {stats['fps']:>6.2f} fps"
            )
    finally:
        channel.close()
        server.stop(0)
    return rows


def write_outputs(rows: list[dict], sizes: dict) -> None:
    """Save the CSV, the Markdown table, the plot and the environment description."""
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Mode | Runtime | Size (MB) | Batch (frames) | Latency / batch (ms, mean · p95) "
        "| ms / frame | Frames/s | "
        "8 cams @ 15 s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        size = sizes.get(r["engine"], {}).get("size_mb", "")
        if "error" in r:
            lines.append(
                f"| {r['mode']} | {r['engine']} | {size} | {r['batch_frames']} | {r['error']} | | | |"
            )
            continue
        ok = "yes" if r["fps"] >= REALTIME_FPS else "no"
        lines.append(
            f"| {r['mode']} | {r['engine']} | {size} | {r['batch_frames']} | "
            f"{r['latency_ms_mean']:.0f} · {r['latency_ms_p95']:.0f} | "
            f"{r['ms_per_frame']:.0f} | {r['fps']:.2f} | {ok} |"
        )
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_fps, ax_lat) = plt.subplots(1, 2, figsize=(12, 4.5))
    measured = [r for r in rows if "error" not in r]
    for mode, engine in sorted({(r["mode"], r["engine"]) for r in measured}):
        series = [r for r in measured if r["mode"] == mode and r["engine"] == engine]
        label = engine if mode == "engine" else f"{engine} via gRPC"
        style = "--" if mode == "grpc" else "-"
        xs = [r["batch_frames"] for r in series]
        ax_fps.plot(xs, [r["fps"] for r in series], style, marker="o", label=label)
        ax_lat.plot(xs, [r["latency_ms_mean"] / 1000 for r in series], style, marker="o", label=label)
    ax_fps.axhline(REALTIME_FPS, color="grey", linewidth=1)
    ax_fps.text(1, REALTIME_FPS, " needed for 8 cameras every 15 s", va="bottom", fontsize=8, color="grey")
    ax_fps.set(xlabel="Batch size (frames, 4 tiles each)", ylabel="Throughput (frames/s)", title="Throughput")
    ax_lat.set(xlabel="Batch size (frames, 4 tiles each)", ylabel="Latency per batch (s)", title="Latency")
    for ax in (ax_fps, ax_lat):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["batch_frames"] for r in measured}))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.grid(alpha=0.3)
    ax_fps.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fps_vs_batch.png", dpi=130)

    import torch

    env = {
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
    }
    for module in ("ultralytics", "onnxruntime", "openvino"):
        try:
            env[module] = __import__(module).__version__
        except ImportError:
            env[module] = None
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))


def run_isolated(args: argparse.Namespace, names: list[str]) -> list[dict]:
    """Benchmark each runtime in its own process so memory is released between runtimes."""
    import subprocess

    rows: list[dict] = []
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [("engine", name) for name in names] + ([("grpc", "auto")] if args.grpc else [])
    for mode, name in jobs:
        part = parts / f"{mode}_{name}.json"
        command = [sys.executable, __file__, "--worker", mode, name, "--batches", *map(str, args.batches)]
        command += ["--repeats", str(args.repeats), "--part", str(part)]
        result = subprocess.run(command, check=False)
        done = json.loads(part.read_text()) if part.exists() else []
        if result.returncode != 0:
            measured = {r["batch_frames"] for r in done}
            failed = [b for b in args.batches if b not in measured]
            reason = "out of memory" if result.returncode == -9 else f"exit code {result.returncode}"
            print(f"{mode} {name}: stopped at batch {failed[0]} ({reason})")
            done.append({"mode": mode, "engine": name, "batch_frames": failed[0], "error": reason})
            part.write_text(json.dumps(done))
        rows += done
    return rows


def main() -> None:
    """Parse options, run the benchmark and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engines", nargs="+", default=None, help="default: every available runtime")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--grpc", action="store_true", help="also measure DetectBatch end to end")
    parser.add_argument("--worker", nargs=2, metavar=("MODE", "ENGINE"), help=argparse.SUPPRESS)
    parser.add_argument("--part", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        mode, name = args.worker
        jpegs = load_frames()
        if mode == "grpc":
            rows = bench_grpc(select_engine(name).name, args.batches, args.repeats, jpegs)
        else:
            rows = bench_engines([name], args.batches, args.repeats, jpegs, Path(args.part))
        Path(args.part).write_text(json.dumps(rows))
        return

    names = args.engines or [spec.name for spec in engine_candidates() if spec.available()]
    run_isolated(args, names)
    # Report on every part measured so far, so one runtime can be re-measured on its own.
    order = {spec.name: i for i, spec in enumerate(engine_candidates())}
    rows = [row for part in sorted((OUT / "parts").glob("*.json")) for row in json.loads(part.read_text())]
    rows.sort(key=lambda r: (r["mode"] == "grpc", order.get(r["engine"], 99), r["batch_frames"]))
    report = ROOT / "models" / "accelerated" / "export_report.json"
    sizes = json.loads(report.read_text()) if report.exists() else {}
    write_outputs(rows, sizes)
    print(f"written to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
