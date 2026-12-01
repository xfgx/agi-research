"""
Procedurally generated task families with ground truth.

Every family is a generator (rng, hard) -> (task, answer). Fresh seeds give
unseen tasks, so a skill cannot pass validation by memorizing the examples it
was shown. `hard=True` widens parameter ranges (longer strings, bigger numbers)
for an out-of-distribution test split.
"""
from __future__ import annotations

import random
import string
from typing import Callable

Gen = Callable[[random.Random, bool], tuple[str, str]]


def _word(rng: random.Random, hard: bool) -> str:
    n = rng.randint(12, 30) if hard else rng.randint(5, 10)
    return "".join(rng.choice("abcdeirstu") for _ in range(n))


def arithmetic(rng, hard):
    a, b, c = (rng.randint(2, 999 if hard else 50) for _ in range(3))
    op1, op2 = rng.choice("+-*"), rng.choice("+-")
    expr = f"{a} {op1} {b} {op2} {c}"
    return f"What is {expr}?", str(eval(expr))  # trusted, generated locally


def letter_count(rng, hard):
    w = _word(rng, hard)
    ch = rng.choice(w)
    return f"How many times does the letter '{ch}' appear in '{w}'?", str(w.count(ch))


def reverse_string(rng, hard):
    n = rng.randint(12, 30) if hard else rng.randint(4, 9)
    s = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(n))
    return f"Reverse the string '{s}'.", s[::-1]


def sort_numbers(rng, hard):
    xs = [rng.randint(1, 10000 if hard else 99) for _ in range(rng.randint(8, 15) if hard else rng.randint(3, 6))]
    return (f"Sort these numbers in ascending order: {', '.join(map(str, xs))}.",
            ", ".join(map(str, sorted(xs))))


def to_binary(rng, hard):
    n = rng.randint(1000, 10**6) if hard else rng.randint(2, 255)
    return f"Convert {n} to binary.", bin(n)[2:]


def digit_sum(rng, hard):
    n = rng.randint(10**8, 10**15) if hard else rng.randint(100, 99999)
    return f"What is the sum of the digits of {n}?", str(sum(map(int, str(n))))


FAMILIES: dict[str, Gen] = {
    "arithmetic": arithmetic,
    "letter_count": letter_count,
    "reverse_string": reverse_string,
    "sort_numbers": sort_numbers,
    "to_binary": to_binary,
    "digit_sum": digit_sum,
}


def sample(family: str, n: int, seed: int, hard: bool = False) -> list[tuple[str, str]]:
    rng = random.Random(f"{family}:{seed}:{hard}")
    return [FAMILIES[family](rng, hard) for _ in range(n)]
