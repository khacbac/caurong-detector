"""Run the training pipeline and record everything in MLflow.

Stages, all in one MLflow run:

1. **data checks** (``pipeline/data_checks.py``): stop on errors, log the report and
   the data fingerprint;
2. **train** with the parameters in ``params.yaml`` (skipped with ``--weights``, which
   evaluates existing weights instead, for example older models);
3. **evaluate** (``pipeline/evaluate.py``): counts, recall, fairness, robustness;
4. **export** to OpenVINO INT8 and check that quantisation does not move the counts;
5. **log the model** as an MLflow pyfunc model (weights, detector code, thresholds);
6. **gate** (``pipeline/gate.py``) against the rules and the current champion;
7. with ``--register``, add a version to the model registry, and with ``--promote``
   move the ``champion`` alias to it if the gate passed.

Examples::

    docker compose -f docker-compose.mlflow.yml up -d          # MLflow UI on http://localhost:5000
    export MLFLOW_TRACKING_URI=http://localhost:5000
    python -m pipeline.run --register --promote                # train, evaluate, gate, promote
    python -m pipeline.run --weights models/best.pt --run-name current --register

Without ``MLFLOW_TRACKING_URI`` the runs go to ``mlflow.db`` and ``mlartifacts/`` in the
repository (view them with ``mlflow ui --backend-store-uri sqlite:///mlflow.db``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference_service.detector import VehicleDetector  # noqa: E402
from pipeline import gate  # noqa: E402
from pipeline.data_checks import validate  # noqa: E402
from pipeline.evaluate import count_metrics, evaluate, load_eval_frames  # noqa: E402
from pipeline.mlflow_model import SIGNATURE, VehicleCounter  # noqa: E402

CHAMPION = "champion"
RUNS_DIR = ROOT / "runs" / "pipeline"


def _metric_name(name: str) -> str:
    """MLflow metric names allow letters, digits and _ - . / and spaces only."""
    return re.sub(r"[^\w\-./ ]", "", name).strip()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(cfg: dict, out_dir: Path) -> Path:
    """Fine-tune the base model with the ``train`` parameters; return the best weights."""
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})  # this pipeline logs to MLflow itself, once
    model = YOLO(str(ROOT / cfg["base_model"]))
    model.train(
        data=str(ROOT / "data" / "dataset.yaml"),
        epochs=cfg["epochs"],
        patience=cfg["patience"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        freeze=cfg["freeze"],
        optimizer=cfg["optimizer"],
        lr0=cfg["lr0"],
        seed=cfg["seed"],
        deterministic=True,
        device=cfg.get("device", "cpu"),
        workers=0,
        project=str(out_dir),
        name="train",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    return out_dir / "train" / "weights" / "best.pt"


def log_training(out_dir: Path) -> None:
    """Log the per-epoch curves and the plots Ultralytics wrote."""
    results = out_dir / "train" / "results.csv"
    if results.exists():
        table = pd.read_csv(results)
        table.columns = [c.strip() for c in table.columns]
        for _, row in table.iterrows():
            step = int(row["epoch"])
            mlflow.log_metrics(
                {f"epoch/{_metric_name(k)}": float(v) for k, v in row.items() if k != "epoch"}, step=step
            )
    for name in ("results.png", "confusion_matrix.png", "BoxPR_curve.png", "args.yaml", "results.csv"):
        path = out_dir / "train" / name
        if path.exists():
            mlflow.log_artifact(str(path), "training")


def checkpoint_params(weights: Path) -> dict[str, str]:
    """Training arguments stored in an Ultralytics checkpoint, for models trained elsewhere."""
    try:
        args = torch.load(weights, map_location="cpu", weights_only=False).get("train_args") or {}
    except Exception:  # noqa: BLE001 - exported or foreign weights carry no arguments
        return {}
    keys = ("epochs", "imgsz", "batch", "freeze", "lr0", "optimizer", "patience", "seed", "name")
    return {f"train.{k}": str(args.get(k)) for k in keys if k in args} | {
        "train.data": Path(str(args.get("data"))).name
    }


def export_int8(weights: Path, imgsz: int) -> Path:
    """Quantise to OpenVINO INT8 next to the weights (not over the deployed models)."""
    from ultralytics import YOLO

    produced = YOLO(str(weights)).export(
        format="openvino",
        imgsz=imgsz,
        dynamic=True,
        int8=True,
        data=str(ROOT / "data" / "calibration.yaml"),
        fraction=1.0,
    )
    return Path(produced)


def champion_metrics(client: MlflowClient, name: str) -> tuple[str | None, dict[str, float] | None]:
    """Return the current champion's version and its run's metrics, if there is one."""
    try:
        version = client.get_model_version_by_alias(name, CHAMPION)
    except mlflow.exceptions.MlflowException:
        return None, None
    return version.version, client.get_run(version.run_id).data.metrics


def apply_overrides(params: dict, overrides: list[str]) -> dict:
    """Apply ``section.key=value`` overrides; values are read as YAML (numbers, booleans, lists)."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot or section not in params or name not in params[section]:
            raise SystemExit(f"--set {item}: expected an existing SECTION.KEY=VALUE from params.yaml")
        params[section][name] = yaml.safe_load(raw)
    return params


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    parser.add_argument("--weights", type=Path, help="evaluate these weights instead of training")
    parser.add_argument("--run-name")
    parser.add_argument("--description", default="")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override a value of params.yaml for this run, e.g. --set train.seed=1",
    )
    parser.add_argument("--no-export", action="store_true", help="skip the INT8 export and its check")
    parser.add_argument("--register", action="store_true", help="add a version to the model registry")
    parser.add_argument("--promote", action="store_true", help="make it the champion if the gate passes")
    return parser.parse_args()


def main() -> int:
    """Run every stage; return 1 when the data checks fail."""
    args = parse_args()
    params = apply_overrides(yaml.safe_load(args.params.read_text()), args.set)
    conf = params["detector"]["class_confidence"]
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(params["mlflow"]["experiment"])
    client = MlflowClient()
    model_name = params["mlflow"]["registered_model"]

    with mlflow.start_run(run_name=args.run_name, description=args.description or None) as run:
        out_dir = RUNS_DIR / run.info.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tags({"git_commit": _git_commit(), "source": "imported" if args.weights else "trained"})

        # 1. data checks
        report = validate()
        mlflow.log_dict(report.to_dict(), "data_report.json")
        mlflow.log_params(
            {
                "data.fingerprint": report.fingerprint[:16],
                "data.train_images": report.images.get("train", 0),
                "data.val_images": report.images.get("val", 0),
                "data.eval_frames": report.eval_frames,
            }
        )
        mlflow.set_tag("data_warnings", len(report.warnings))
        if not report.ok:
            mlflow.set_tag("status", "failed data checks")
            print("data checks failed:\n  " + "\n  ".join(report.errors))
            return 1

        # 2. train, or take existing weights
        if args.weights:
            weights = args.weights.resolve()
            mlflow.log_params(checkpoint_params(weights))
        else:
            mlflow.log_params({f"train.{k}": v for k, v in params["train"].items()})
            weights = train(params["train"], out_dir)
            log_training(out_dir)
        mlflow.log_params({f"detector.conf_{k}": v for k, v in conf.items()})

        # 3. evaluate
        metrics = evaluate(weights, conf)

        # 4. export and check INT8
        if not args.no_export:
            local = out_dir / "weights.pt"
            shutil.copy(weights, local)
            int8_dir = export_int8(local, params["train"]["imgsz"])
            frames, hand = load_eval_frames()
            metrics.update(
                count_metrics(VehicleDetector(int8_dir, class_confidence=conf), frames, hand, "int8_")
            )
            mlflow.log_artifacts(str(int8_dir), "openvino_int8")
        mlflow.log_metrics({_metric_name(k): v for k, v in metrics.items()})

        # 5. the model itself
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=VehicleCounter(),
            artifacts={"weights": str(weights)},
            code_paths=[str(ROOT / "inference_service")],
            model_config={"class_confidence": conf},
            signature=SIGNATURE,
            pip_requirements=[
                "ultralytics==8.4.229",
                "opencv-python-headless>=4.10",
                "torch",
                "torchvision",
                "pandas",
            ],
        )

        # 6. gate
        champion_version, champion = champion_metrics(client, model_name)
        result = gate.check(metrics, params["gate"], champion)
        mlflow.log_dict(
            {
                "passed": result.passed,
                "reasons": result.reasons,
                "notes": result.notes,
                "compared_with_champion_version": champion_version,
            },
            "gate.json",
        )
        mlflow.log_metric("gate_passed", float(result.passed))
        mlflow.set_tag("gate", "passed" if result.passed else "failed: " + "; ".join(result.reasons))

        # 7. registry
        if args.register:
            version = mlflow.register_model(info.model_uri, model_name)
            client.set_model_version_tag(
                model_name, version.version, "gate", "passed" if result.passed else "failed"
            )
            if args.description:
                client.update_model_version(model_name, version.version, description=args.description)
            print(f"registered {model_name} version {version.version}")
            if args.promote and result.passed:
                client.set_registered_model_alias(model_name, CHAMPION, version.version)
                print(f"version {version.version} is now @{CHAMPION}")
            elif args.promote:
                print(f"not promoted: {'; '.join(result.reasons)}")

        summary = {k: round(v, 3) for k, v in metrics.items() if not k.startswith("epoch/")}
        print(
            json.dumps(
                {"run_id": run.info.run_id, "gate": result.passed, "reasons": result.reasons, **summary},
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
