"""Write the experiment comparison from MLflow into docs/EXPERIMENTS.md.

The table between the ``runs:start`` and ``runs:end`` markers is regenerated from
every run of the experiment, oldest first, with the registry version and alias of
each; the text around it is left alone::

    MLFLOW_TRACKING_URI=http://localhost:5000 python -m pipeline.report
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import yaml  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "EXPERIMENTS.md"
START, END = "<!-- runs:start -->", "<!-- runs:end -->"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.0%}".replace("+0%", "0%")


def _share(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _num(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def runs_table(client: MlflowClient, experiment: str, model_name: str) -> str:
    """Markdown table of every finished run, oldest first."""
    exp = client.get_experiment_by_name(experiment)
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    versions = {v.run_id: v for v in client.search_model_versions(f"name='{model_name}'")}
    aliases = {}
    for alias, version in client.get_registered_model(model_name).aliases.items():
        aliases[str(version)] = alias
    header = (
        "| Run | Nguồn | Epoch, seed | Ô tô: sai lệch | Xe máy: sai lệch | Xe máy: MAE/khung | Xe máy: r | "
        "Xe máy phía xa: recall | Xe tải: recall | INT8 xe máy: sai lệch | Cổng kiểm định | Registry |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    rows = []
    for run in runs:
        if run.info.status != "FINISHED":
            continue
        m, p, t = run.data.metrics, run.data.params, run.data.tags
        version = versions.get(run.info.run_id)
        registry = "—"
        if version:
            registry = f"v{version.version}"
            if str(version.version) in aliases:
                registry += f" **@{aliases[str(version.version)]}**"
        gate = "qua" if m.get("gate_passed") == 1.0 else "không qua"
        source = "train trong pipeline" if t.get("source") == "trained" else "nhập model có sẵn"
        rows.append(
            f"| {run.info.run_name} | {source} "
            f"| {p.get('train.epochs', '—')}, {p.get('train.seed', '—')} "
            f"| {_pct(m.get('car_count_error'))} | {_pct(m.get('motorbike_count_error'))} "
            f"| {_num(m.get('motorbike_mae'))} | {_num(m.get('motorbike_r'), 2)} "
            f"| {_share(m.get('motorbike_recall_far'))} | {_share(m.get('truck_recall'))} "
            f"| {_pct(m.get('int8_motorbike_count_error'))} | {gate} | {registry} |"
        )
    return header + "\n" + "\n".join(rows)


def main() -> None:
    """Regenerate the table in docs/EXPERIMENTS.md."""
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    table = runs_table(MlflowClient(), params["mlflow"]["experiment"], params["mlflow"]["registered_model"])
    text = DOC.read_text() if DOC.exists() else f"# Thí nghiệm\n\n{START}\n{END}\n"
    if START not in text or END not in text:
        sys.exit(f"{DOC} has no {START} / {END} markers")
    text = re.sub(f"{re.escape(START)}.*?{re.escape(END)}", f"{START}\n{table}\n{END}", text, flags=re.S)
    DOC.write_text(text)
    print(f"updated {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
