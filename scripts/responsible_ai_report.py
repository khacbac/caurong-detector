"""Run the Responsible AI checks and write their numbers and figures to docs/rai/.

* fairness: recall per vehicle class, apparent size and side of the junction, on the
  30 hand-corrected tiles (counting zone only), and count error per traffic density
  on the 9 hand-counted frames;
* robustness: count error and drift z-score of the 9 frames under 12 degraded
  conditions (dusk, glare, fog, blur, noise);
* explanations: EigenCAM heat maps of two validation tiles.

    python scripts/responsible_ai_report.py

The analysis is written up in docs/RESPONSIBLE_AI.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference_service.detector_accelerated import AcceleratedVehicleDetector, select_engine  # noqa: E402
from responsible_ai import fairness as fair  # noqa: E402
from responsible_ai.explain import eigencam, overlay  # noqa: E402
from responsible_ai.robustness import evaluate_conditions  # noqa: E402
from stream_ingestion.drift import DriftReference  # noqa: E402

OUT = ROOT / "docs" / "rai"
CAR, MOTO = "#7A8699", "#D9720B"  # muted comparator, focal series (as in the slides)
EXPLAIN_TILES = ("t09_0054_r0c1", "t11_0106_r1c1")  # validation tiles: far side, near side


def style() -> None:
    """Plain matplotlib settings shared by the figures (open frame, three font sizes)."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


# --- fairness ------------------------------------------------------------------------------


def fairness_numbers(model) -> dict:
    """Recall by class, size and side; precision by class; class confusions."""
    ev = fair.evaluate_tiles(model, ROOT / "data")
    pairs = [(name, m) for (_, name), m in zip(ev["tiles"], ev["matches"], strict=True)]

    def table(key):
        return {
            group: {"labels": t.labels, "found": t.hits, "wrong_class": t.confused}
            for group, t in sorted(fair.group_recall(pairs, key).items())
        }

    return {
        "tiles": len(pairs),
        "by_class": table(lambda tile, box: box.cls),
        "by_size": table(lambda tile, box: f"{box.cls}|{fair.size_bucket(box.frame_size)}"),
        "by_side": table(lambda tile, box: f"{box.cls}|{fair.position_of(tile)}"),
        "precision": {
            c: {"correct": a, "predicted": b} for c, (a, b) in fair.precision_by_class(pairs).items()
        },
        "confusions": [
            {"label": a, "predicted": b, "count": n}
            for (a, b), n in Counter((lab.cls, p.cls) for _, m in pairs for lab, p in m.confused).items()
        ],
    }


def density_numbers(detector, frames, rows) -> list[dict]:
    """Model count against hand count for each of the 9 frames."""
    results = detector.detect_many(frames)
    out = []
    for row, result in zip(rows, results, strict=True):
        out.append(
            {
                "frame": row["frame"],
                "hand_car": int(row["car"]),
                "hand_motorbike": int(row["motorbike"]),
                "model_car": result.roi_counts["car"],
                "model_motorbike": result.roi_counts["motorbike"],
            }
        )
    return out


def plot_fairness(numbers: dict) -> plt.Figure:
    """Recall by apparent size (a) and by side of the junction (b), cars against motorbikes."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [2, 1], "wspace": 0.35}
    )
    sizes = [name for name, _, _ in fair.SIZE_BUCKETS]
    for ax, key, groups in ((ax_a, "by_size", sizes), (ax_b, "by_side", ["far side", "near side"])):
        for offset, cls, colour, marker in ((-0.12, "car", CAR, "s"), (0.12, "motorbike", MOTO, "o")):
            xs, ys, lo, hi = [], [], [], []
            for i, group in enumerate(groups):
                t = numbers[key].get(f"{cls}|{group}")
                if not t or not t["labels"]:
                    continue
                low, high = wilson(t["found"], t["labels"])
                xs.append(i + offset)
                ys.append(t["found"] / t["labels"])
                lo.append(ys[-1] - low)
                hi.append(high - ys[-1])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, color=colour, ms=5, capsize=0, elinewidth=1.2)
        ax.set_xticks(range(len(groups)))
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.5, len(groups) - 0.5)
    ax_a.set_xticklabels(["< 10", "10–14", "14–20", "≥ 20"])
    ax_a.set_xlabel("Chiều dài xe trên khung hình (px)")
    ax_a.set_ylabel("Tỉ lệ xe được tìm thấy (recall)")
    ax_a.set_title("Ô tô nhỏ hơn 10 px phần lớn bị bỏ sót")
    ax_b.set_xticklabels(["Phía xa", "Phía gần"])
    ax_b.set_xlabel("Phía nút giao")
    ax_b.set_title("Xe máy phía xa bị sót nhiều hơn")
    ax_b.tick_params(labelleft=False)
    handles = [
        plt.Line2D([], [], marker="s", ls="", color=CAR, ms=5, label="Ô tô"),
        plt.Line2D([], [], marker="o", ls="", color=MOTO, ms=5, label="Xe máy"),
    ]
    ax_a.legend(handles=handles, loc="lower right", handletextpad=0.3)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(
            -0.16 if ax is ax_a else -0.1,
            1.06,
            letter,
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=10,
        )
    return fig


# --- robustness ----------------------------------------------------------------------------

GROUP_STYLE = {
    "original": ("Khung gốc", "*", "#1A1A1A"),
    "darker": ("Tối hơn", "v", "#2F5C8F"),
    "brighter": ("Sáng hơn", "^", "#6FA8DC"),
    "fog": ("Sương mù", "D", "#7A8699"),
    "blur": ("Mờ", "o", "#D9720B"),
    "noise": ("Nhiễu", "s", "#9A5507"),
    "dusk": ("Chạng vạng", "P", "#5B3A8C"),
}


def plot_robustness(results) -> plt.Figure:
    """Motorbike count error against the drift z-score, with the alert threshold."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.axhspan(-10, 10, color="#E8E8E8", zorder=0)
    ax.axvline(3, color="#6B6B6B", lw=1, ls="--", zorder=1)
    ax.text(3.15, -32, "ngưỡng cảnh báo ImageDrift (|z| = 3)", color="#4A4A4A", fontsize=8, va="bottom")
    ax.text(19.6, 8, "sai số ±10%", color="#4A4A4A", fontsize=8, ha="right", va="top")
    seen = set()
    for r in results:
        label, marker, colour = GROUP_STYLE[r.group]
        ax.plot(
            r.max_abs_z,
            100 * r.motorbike_error,
            marker,
            color=colour,
            ms=7 if r.group == "original" else 6,
            label=None if r.group in seen else label,
            zorder=3,
        )
        seen.add(r.group)
    ax.set_xlim(0, 20)
    ax.set_ylim(-100, 15)
    ax.set_xlabel("Drift hình ảnh: |z| lớn nhất, trung bình 9 khung")
    ax.set_ylabel("Sai số đếm xe máy so với đếm tay (%)")
    ax.set_title("Mọi điều kiện làm số xe máy sai hơn 10% đều vượt ngưỡng cảnh báo")
    ax.legend(loc="lower right", ncol=2, handletextpad=0.3, columnspacing=1.0)
    return fig


# --- explanations --------------------------------------------------------------------------


def plot_explanations(model) -> plt.Figure:
    """Draw detections against labels (left) and the EigenCAM map of layer P3 (right)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.6), gridspec_kw={"wspace": 0.03, "hspace": 0.12})
    for row, name in enumerate(EXPLAIN_TILES):
        tile = cv2.imread(str(ROOT / "data" / "val" / "images" / f"{name}.jpg"))
        height, width = tile.shape[:2]
        labels = [
            b
            for b in fair.load_labels(ROOT / "data" / "val" / "labels" / f"{name}.txt", width, height)
            if fair.in_zone(name, b)
        ]
        predictions = [b for b in fair.predict_tiles(model, [tile])[0] if fair.in_zone(name, b)]
        m = fair.match(labels, predictions, threshold=0.3)
        drawn = tile.copy()
        for label, _ in m.hits:
            _box(drawn, label, (60, 200, 60))
        for label in m.missed:
            _box(drawn, label, (40, 40, 230))
        for pred in m.false:
            _box(drawn, pred, (0, 165, 255))
        cam = overlay(tile, eigencam(model, tile), alpha=0.55)
        side = "Phía xa" if fair.position_of(name) == "far side" else "Phía gần"
        for col, image in enumerate((drawn, cam)):
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_title(f"{side}: phát hiện so với nhãn", fontsize=8)
        axes[row, 1].set_title(f"{side}: EigenCAM lớp P3", fontsize=8)
    fig.text(
        0.125,
        0.935,
        "Khung xanh lá = tìm đúng, đỏ = bỏ sót, cam = thừa. "
        "Bản đồ nhiệt: càng sáng, lớp P3 càng phản ứng mạnh.",
        fontsize=8,
        ha="left",
    )
    return fig


def _box(image: np.ndarray, box: fair.Box, colour: tuple[int, int, int]) -> None:
    cv2.rectangle(image, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), colour, 2)


# --- main ----------------------------------------------------------------------------------


def main() -> dict:
    """Compute every check, write the JSON and the figures, and return the figures for checking."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()

    from ultralytics import YOLO

    model = YOLO(str(ROOT / "models" / "best.pt"))
    detector = AcceleratedVehicleDetector(select_engine("openvino_int8"), max_batch_frames=16)
    rows = list(csv.DictReader((ROOT / "data" / "eval" / "manual_counts.csv").open()))
    frames = [cv2.imread(str(ROOT / "data" / "eval" / "frames" / f"{r['frame']}.jpg")) for r in rows]
    hand = {c: sum(int(r[c]) for r in rows) for c in ("car", "motorbike")}
    reference = DriftReference.load(ROOT / "monitoring" / "drift_reference.json")

    fairness_result = fairness_numbers(model)
    density = density_numbers(detector, frames, rows)
    robustness = evaluate_conditions(detector, frames, hand, reference)
    (args.out / "fairness.json").write_text(json.dumps(fairness_result, indent=2) + "\n")
    (args.out / "density.json").write_text(json.dumps(density, indent=2) + "\n")
    (args.out / "robustness.json").write_text(json.dumps([vars(r) for r in robustness], indent=2) + "\n")

    figures = {
        "fairness.png": plot_fairness(fairness_result),
        "robustness.png": plot_robustness(robustness),
        "eigencam.png": plot_explanations(model),
    }
    for name, fig in figures.items():
        fig.savefig(args.out / name)
    print(f"wrote {', '.join(sorted(p.name for p in args.out.iterdir()))} to {args.out}")
    return figures


if __name__ == "__main__":
    main()
