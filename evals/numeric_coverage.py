"""Measure the extrapolation trade-off for structured arithmetic reuse.

The gate's `mul(p0,p1)` hypothesis is mathematically natural, but finite traces
cannot prove that no piecewise alternative agrees on the observed points. This
small, deterministic evaluation compares an unbounded structural policy with a
range-guarded policy. The adversarial oracle is deliberately synthetic; it is
not a claim about the real calculator.
"""
from __future__ import annotations

from dataclasses import dataclass


TRAIN = ((5, 5), (9, 9), (3, 7))
HOLDOUTS = ((17, 23), (4, 11), (7, 8), (3, 100))


@dataclass(frozen=True)
class Result:
    policy: str
    predictions: dict[str, int | None]
    false_admissions: int
    abstentions: int


def adversarial_oracle(pair: tuple[int, int]) -> int:
    """A finite-data-consistent alternative: multiply only in the seen box."""
    left, right = pair
    return left * right if left <= 9 and right <= 9 else left + right


def run(range_guard: bool) -> Result:
    mins = tuple(min(pair[i] for pair in TRAIN) for i in range(2))
    maxs = tuple(max(pair[i] for pair in TRAIN) for i in range(2))
    predictions: dict[str, int | None] = {}
    false_admissions = 0
    abstentions = 0
    for left, right in HOLDOUTS:
        task = f"{left} * {right}"
        in_range = all(lo <= value <= hi for value, lo, hi in zip((left, right), mins, maxs))
        prediction = left * right if (not range_guard or in_range) else None
        predictions[task] = prediction
        if prediction is None:
            abstentions += 1
        elif prediction != adversarial_oracle((left, right)):
            false_admissions += 1
    return Result(
        policy="range_guard" if range_guard else "unbounded_structure",
        predictions=predictions,
        false_admissions=false_admissions,
        abstentions=abstentions,
    )


def main() -> int:
    for guarded in (False, True):
        result = run(guarded)
        print({
            "policy": result.policy,
            "predictions": result.predictions,
            "false_admissions_against_synthetic_oracle": result.false_admissions,
            "abstentions": result.abstentions,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
