"""
Small statistics helpers so that claims match the evidence.

paired_bootstrap(a, b): per-task outcomes (0/1) of two arms on the SAME tasks; returns
the mean difference b - a and a 95% bootstrap confidence interval. A claimed gain needs
the whole interval above 0.
"""
from __future__ import annotations

import random


def paired_bootstrap(a: list, b: list, iters: int = 5000, seed: int = 0) -> dict:
    assert len(a) == len(b) and a, "paired outcomes required"
    rng = random.Random(seed)
    n = len(a)
    diffs = [y - x for x, y in zip(a, b)]
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo, hi = boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]
    return {"diff": mean, "ci95": (lo, hi), "significant": lo > 0 or hi < 0, "n": n}
