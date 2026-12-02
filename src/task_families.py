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


# --- harder families: long, exact, character-level work where LLMs slip ---

def caesar_shift(rng, hard):
    n = rng.randint(25, 45) if hard else rng.randint(10, 18)
    s = "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    k = rng.randint(1, 25)
    enc = "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in s)
    return f"Shift every letter of '{s}' forward by {k} positions in the alphabet (wrapping z to a).", enc


def run_length(rng, hard):
    groups = rng.randint(8, 14) if hard else rng.randint(4, 7)
    s, prev = "", ""
    for _ in range(groups):
        c = rng.choice([x for x in "abcdxyz" if x != prev])
        s += c * rng.randint(1, 12 if hard else 5)
        prev = c
    enc, i = "", 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        enc += f"{j - i}{s[i]}"
        i = j
    return f"Run-length encode '{s}' as count followed by letter (e.g. aaab -> 3a1b).", enc


def count_vowels(rng, hard):
    n = rng.randint(60, 120) if hard else rng.randint(25, 45)
    s = "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    return f"How many vowels (a, e, i, o, u) are in '{s}'?", str(sum(c in "aeiou" for c in s))


FAMILIES: dict[str, Gen] = {
    "arithmetic": arithmetic,
    "letter_count": letter_count,
    "reverse_string": reverse_string,
    "sort_numbers": sort_numbers,
    "to_binary": to_binary,
    "digit_sum": digit_sum,
    "caesar_shift": caesar_shift,
    "run_length": run_length,
    "count_vowels": count_vowels,
}


# --- Stage 6: composite families (each combines two existing ones) -----------

def _lcs(a: str, b: str) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def _pal_count(s: str) -> int:
    return sum(s[i:j] == s[i:j][::-1] for i in range(len(s)) for j in range(i + 1, len(s) + 1))


def lcs_of_binaries(rng, hard):            # to_binary + longest_common_subsequence
    hi = 2 ** 60 if hard else 255
    a, b = rng.randint(2, hi), rng.randint(2, hi)
    return (f"What is the length of the longest common subsequence of the binary representations "
            f"of {a} and {b}? Answer with just the integer.", str(_lcs(bin(a)[2:], bin(b)[2:])))


def palindromes_in_binary(rng, hard):      # to_binary + count_palindromic_substrings
    n = rng.randint(2 ** 30, 2 ** 45) if hard else rng.randint(5, 255)
    return (f"How many palindromic substrings does the binary representation of {n} have? "
            "Substrings at different positions count separately. Answer with just the integer.",
            str(_pal_count(bin(n)[2:])))


def rle_inversions(rng, hard):             # run_length + count_inversions
    groups = rng.randint(15, 25) if hard else rng.randint(4, 7)
    s, prev = "", ""
    runs = []
    for _ in range(groups):
        c = rng.choice([x for x in "abcd" if x != prev])
        k = rng.randint(1, 9)
        s += c * k
        runs.append(k)
        prev = c
    inv = sum(runs[i] > runs[j] for i in range(len(runs)) for j in range(i + 1, len(runs)))
    return (f"Run-length encode '{s}', then count the inversions in the list of run lengths "
            "(pairs i<j with length[i] > length[j]). Answer with just the integer.", str(inv))


def reverse_binary(rng, hard):             # to_binary + reverse_string (offline demo)
    n = rng.randint(1000, 10 ** 6) if hard else rng.randint(2, 255)
    return f"Reverse the binary representation of {n}.", bin(n)[2:][::-1]


COMPOSITE: dict[str, Gen] = {
    "lcs_of_binaries": lcs_of_binaries,
    "palindromes_in_binary": palindromes_in_binary,
    "rle_inversions": rle_inversions,
    "reverse_binary": reverse_binary,
}


# --- Stage 7: formally verified families (graded by the Lean kernel) -----------

_LEAN_SUFFIX = (" Reply with only the Lean 4 proof that goes after `:=` (core Lean 4, no Mathlib), "
                "e.g. `by omega` or a term.")


def lean_linear(rng, hard):
    k = rng.randint(3, 5) if hard else 2
    vs = rng.sample("xyzuvw", k)
    lows = [rng.randint(-20, 20) for _ in vs]
    coef = [rng.randint(1, 9) for _ in vs]
    hyps = " ".join(f"(h{i} : {v} ≥ {lo})" for i, (v, lo) in enumerate(zip(vs, lows)))
    lhs = " + ".join(f"{c} * {v}" for c, v in zip(coef, vs))
    stmt = f"({' '.join(vs)} : Int) {hyps} : {lhs} ≥ {sum(c * lo for c, lo in zip(coef, lows))}"
    return f"Prove in Lean 4: theorem t {stmt}." + _LEAN_SUFFIX, stmt


def lean_monotone(rng, hard):
    n = rng.randint(3, 4) if hard else rng.randint(1, 2)    # number of factor pairs
    names = rng.sample("abcdefghjkmnpq", 2 * n)
    lo, hi = names[:n], names[n:]
    hyps = " ".join(f"(h{i} : {l} ≤ {h})" for i, (l, h) in enumerate(zip(lo, hi)))
    k = rng.randint(1, 9)
    left, right = " * ".join(lo), " * ".join(hi)
    if rng.random() < 0.5:
        left, right = f"{k} * {left}", f"{k} * {right}"
    if rng.random() < 0.5:
        left, right = f"{left} + {k}", f"{right} + {k}"
    stmt = f"({' '.join(names)} : Nat) {hyps} : {left} ≤ {right}"
    return f"Prove in Lean 4: theorem t {stmt}." + _LEAN_SUFFIX, stmt


FORMAL: dict[str, Gen] = {"lean_linear": lean_linear, "lean_monotone": lean_monotone}


# Model-proposed families (Stage 4a): name -> generator source, run in the sandbox.
DYNAMIC: dict[str, str] = {}
_DYN_CACHE: dict = {}


def register_family(name: str, code: str) -> None:
    DYNAMIC[name] = code


def sample(family: str, n: int, seed: int, hard: bool = False) -> list[tuple[str, str]]:
    key = f"{family}:{seed}:{hard}"
    if family in FAMILIES or family in COMPOSITE or family in FORMAL:
        gen = FAMILIES.get(family) or COMPOSITE.get(family) or FORMAL[family]
        rng = random.Random(key)
        return [gen(rng, hard) for _ in range(n)]
    if (key, n) not in _DYN_CACHE:
        from sandbox import run_generator
        res = run_generator(DYNAMIC[family], [(key, hard, n)])
        if res["jobs"] is None:
            raise RuntimeError(f"family {family!r} generator failed: {res['error']}")
        _DYN_CACHE[(key, n)] = res["jobs"][0]
    return list(_DYN_CACHE[(key, n)])
