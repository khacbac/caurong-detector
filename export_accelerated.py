"""Compile the fine-tuned YOLO26 weights into hardware-optimised runtimes.

Targets (each written to ``models/accelerated/<target>/``):

==============  ===========================  ==============================================
Target          File                         Runs on
==============  ===========================  ==============================================
onnx_fp32       best.onnx                    ONNX Runtime, CPU or CUDA execution provider
onnx_fp16       best.onnx                    ONNX Runtime; weights and maths in half precision
openvino_fp32   best_openvino_model/         Intel CPU / iGPU (OpenVINO)
openvino_fp16   best_openvino_model/         Same, weights compressed to FP16
openvino_int8   best_openvino_model/         Same, INT8 post-training quantisation (NNCF)
tensorrt_fp16   best.engine                  NVIDIA GPU only (skipped when CUDA is absent)
==============  ===========================  ==============================================

All targets take a dynamic batch dimension so the batched gRPC server can send
any number of tiles (4 per camera frame) in one call. A summary with file sizes
and export times is written to ``models/accelerated/export_report.json``.

Example:
    python export_accelerated.py                       # every target this machine supports
    python export_accelerated.py --targets openvino_fp16 openvino_int8

"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "models" / "accelerated"
TARGETS = ("onnx_fp32", "onnx_fp16", "openvino_fp32", "openvino_fp16", "openvino_int8", "tensorrt_fp16")


def size_mb(path: Path) -> float:
    """Return the size of a file, or of every file under a folder, in MB."""
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 1024**2, 2)


def _move(produced: str | Path, target: str) -> Path:
    """Move an exported file or folder into ``models/accelerated/<target>/``."""
    produced = Path(produced)
    dest_dir = OUT_DIR / target
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    dest = dest_dir / produced.name
    shutil.move(str(produced), dest)
    return dest


def export_onnx_fp32(weights: Path, imgsz: int) -> Path:
    """Export to ONNX (FP32, dynamic batch, graph simplified)."""
    produced = YOLO(str(weights)).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True)
    return _move(produced, "onnx_fp32")


def export_onnx_fp16(weights: Path, imgsz: int) -> Path:
    """Convert the FP32 ONNX graph to FP16, keeping FP32 inputs and outputs.

    Ultralytics only exports half-precision ONNX on a GPU, so the conversion is done
    on the graph itself; the result runs on any ONNX Runtime execution provider.
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    source = OUT_DIR / "onnx_fp32" / "best.onnx"
    if not source.exists():
        source = export_onnx_fp32(weights, imgsz)
    # ONNX Runtime's converter keeps the ops that need FP32 inputs (Resize, Range...) in FP32.
    model = convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    dest_dir = OUT_DIR / "onnx_fp16"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "best.onnx"
    onnx.save(model, str(dest))
    return dest


def _export_openvino(weights: Path, imgsz: int, target: str, **kwargs: object) -> Path:
    produced = YOLO(str(weights)).export(format="openvino", imgsz=imgsz, dynamic=True, **kwargs)
    return _move(produced, target)


def export_openvino_fp32(weights: Path, imgsz: int) -> Path:
    """Export to OpenVINO IR with FP32 weights."""
    return _export_openvino(weights, imgsz, "openvino_fp32", half=False)


def export_openvino_fp16(weights: Path, imgsz: int) -> Path:
    """Export to OpenVINO IR with weights compressed to FP16."""
    return _export_openvino(weights, imgsz, "openvino_fp16", half=True)


def export_openvino_int8(weights: Path, imgsz: int) -> Path:
    """Quantise to INT8 with NNCF, calibrated on every training and validation tile."""
    return _export_openvino(
        weights, imgsz, "openvino_int8", int8=True, data=str(ROOT / "data" / "calibration.yaml"), fraction=1.0
    )


def export_tensorrt_fp16(weights: Path, imgsz: int) -> Path:
    """Build a TensorRT FP16 engine (NVIDIA GPU only) for batches of up to 32 tiles."""
    produced = YOLO(str(weights)).export(
        format="engine", imgsz=imgsz, half=True, dynamic=True, batch=32, device=0
    )
    return _move(produced, "tensorrt_fp16")


EXPORTERS: dict[str, Callable[[Path, int], Path]] = {
    "onnx_fp32": export_onnx_fp32,
    "onnx_fp16": export_onnx_fp16,
    "openvino_fp32": export_openvino_fp32,
    "openvino_fp16": export_openvino_fp16,
    "openvino_int8": export_openvino_int8,
    "tensorrt_fp16": export_tensorrt_fp16,
}


def main() -> None:
    """Export the requested targets and write the size report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    args = parser.parse_args()

    weights = Path(args.weights)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "export_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    # Ultralytics stores .pt checkpoints with FP16 weights (computed in FP32 at run time).
    report["pytorch"] = {"path": str(weights.relative_to(ROOT)), "size_mb": size_mb(weights)}

    for target in args.targets:
        if target == "tensorrt_fp16" and not torch.cuda.is_available():
            print("skip tensorrt_fp16: no CUDA GPU on this machine")
            continue
        start = time.perf_counter()
        path = EXPORTERS[target](weights, args.imgsz)
        report[target] = {
            "path": str(path.relative_to(ROOT)),
            "size_mb": size_mb(path),
            "export_s": round(time.perf_counter() - start, 1),
        }
        print(f"{target:<15} {report[target]['size_mb']:>7.2f} MB  {path.relative_to(ROOT)}")

    report_path.write_text(json.dumps(report, indent=2))
    print(f"report: {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
