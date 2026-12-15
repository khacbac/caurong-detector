"""Promotion gate: decide whether a candidate model may replace the champion.

The rules come from ``params.yaml`` (``gate``). A candidate must be accurate on
its own (count error, correlation), fair enough (motorbikes on the far side of the
junction), survive INT8 quantisation, and not be clearly worse than the current
champion. Every failed rule is reported, so a rejected run says why.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateResult:
    """Whether the candidate passed, and the reason for each failed or skipped rule."""

    passed: bool = True
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        """Record a failed rule."""
        self.passed = False
        self.reasons.append(reason)


def check(
    metrics: dict[str, float], rules: dict[str, float], champion: dict[str, float] | None = None
) -> GateResult:
    """Apply every rule to the candidate's metrics (and the champion's, when there is one)."""
    result = GateResult()
    limit = rules["max_abs_count_error"]
    for cls in ("car", "motorbike"):
        error = metrics[f"{cls}_count_error"]
        if abs(error) > limit:
            result.fail(f"{cls} count error {error:+.0%} is beyond ±{limit:.0%}")
    if metrics["motorbike_r"] < rules["min_motorbike_r"]:
        result.fail(f"motorbike correlation {metrics['motorbike_r']:.2f} < {rules['min_motorbike_r']}")
    far = metrics.get("motorbike_recall_far")
    if far is None:
        result.fail("far-side motorbike recall was not measured")
    elif far < rules["min_far_side_motorbike_recall"]:
        result.fail(f"far-side motorbike recall {far:.1%} < {rules['min_far_side_motorbike_recall']:.0%}")
    if "int8_motorbike_count_error" in metrics:
        for cls in ("car", "motorbike"):
            shift = metrics[f"int8_{cls}_count_error"] - metrics[f"{cls}_count_error"]
            if abs(shift) > rules["max_int8_count_shift"]:
                result.fail(f"INT8 export moves the {cls} total by {shift:+.0%}")
    else:
        result.notes.append("no INT8 export in this run: quantisation not checked")
    if champion:
        regression = metrics["motorbike_mae"] - champion["motorbike_mae"]
        if regression > rules["max_motorbike_mae_regression"]:
            result.fail(
                f"motorbike MAE {metrics['motorbike_mae']:.1f} is {regression:.1f} worse than the champion's "
                f"{champion['motorbike_mae']:.1f}"
            )
    else:
        result.notes.append("no champion yet: compared with the rules only")
    return result
