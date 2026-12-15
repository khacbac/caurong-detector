"""Fine-tune YOLO26 on the Tây Cầu Rồng dataset.

The run starts from a YOLO26s model already trained on VisDrone (aerial,
high-angle views), freezes the first 10 layers and fine-tunes the rest on the
30 hand-corrected tiles in ``data/``. Results (weights, ``results.csv``, mAP and
PR curves) are written to ``runs/train/<name>/`` and the final validation to
``runs/train/<name>_val/``. The best weights are copied to ``models/best.pt`` when ``--promote`` is given.

Example:
    python train_yolo26.py --device cpu --promote

"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        default=str(ROOT / "models" / "yolo26s_visdrone.pt"),
        help="Starting weights (default: VisDrone-pretrained YOLO26s).",
    )
    parser.add_argument("--data", default=str(ROOT / "data" / "dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--device", default="0", help="'0' for the first GPU, or 'cpu'.")
    parser.add_argument("--name", default="caurong_ft")
    parser.add_argument(
        "--promote", action="store_true", help="Copy the best weights to models/best.pt after training."
    )
    return parser.parse_args()


def main() -> None:
    """Train, validate and optionally promote the best weights."""
    args = parse_args()
    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        optimizer="AdamW",
        lr0=args.lr0,
        device=args.device,
        workers=0,
        seed=0,
        project=str(ROOT / "runs" / "train"),
        name=args.name,
        exist_ok=True,
        plots=True,
    )
    run_dir = ROOT / "runs" / "train" / args.name
    best = run_dir / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs" / "train"),
        name=f"{args.name}_val",
        exist_ok=True,
    )
    print(f"best weights: {best}")
    print(f"val mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
    if args.promote:
        shutil.copy(best, ROOT / "models" / "best.pt")
        print(f"promoted to {ROOT / 'models' / 'best.pt'}")


if __name__ == "__main__":
    main()
