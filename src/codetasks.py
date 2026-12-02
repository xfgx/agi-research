"""
Stage 10: open-ended tasks verified by tests, not by a single gold string.

Each task asks for a Python FUNCTION. Many different programs are correct; the
oracle is behavioural: the function is run in the sandbox against tests computed
by a hidden reference implementation. Tests are split:

  public  (5)   shown in the prompt and usable as repair feedback
  hidden  (25)  never shown; the only basis of the final grade

Templates are parameterised, so every task is a distinct specification
(different constants, names and behaviours), and \`hard=True\` adds larger and
edge-case inputs to the hidden tests.
"""
from __future__ import annotations

import random
import string


def _rand_list(rng, hard, lo=-50, hi=50):
    return [rng.randint(lo, hi) for _ in range(rng.randint(0, 40 if hard else 8))]


def _rand_str(rng, hard, alpha="abcxyz "):
    return "".join(rng.choice(alpha) for _ in range(rng.randint(0, 60 if hard else 12)))


TEMPLATES = []


def template(fn):
    TEMPLATES.append(fn)
    return fn


@template
def sum_divisible(rng):
    k = rng.randint(2, 9)
    name = f"sum_div_{k}"
    spec = f"def {name}(xs: list[int]) -> int: return the sum of the elements of xs that are divisible by {k} (0 if none)."
    return name, spec, (lambda xs: sum(x for x in xs if x % k == 0)), (lambda r, h: (_rand_list(r, h),))


@template
def rotate(rng):
    name = "rotate_right"
    spec = (f"def {name}(xs: list[int], r: int) -> list[int]: rotate xs to the right by r positions "
            "(r may be larger than len(xs) or negative; negative rotates left). Empty list stays empty.")
    def ref(xs, r):
        if not xs:
            return []
        r %= len(xs)
        return xs[-r:] + xs[:-r] if r else list(xs)
    return name, spec, ref, (lambda r, h: (_rand_list(r, h), r.randint(-100, 100)))


@template
def longest_run(rng):
    c = rng.choice("abcxyz")
    name = f"longest_run_{c}"
    spec = f"def {name}(s: str) -> int: length of the longest block of consecutive '{c}' characters in s (0 if none)."
    def ref(s):
        best = cur = 0
        for ch in s:
            cur = cur + 1 if ch == c else 0
            best = max(best, cur)
        return best
    return name, spec, ref, (lambda r, h: (_rand_str(r, h, "abcxyz"),))


@template
def recurrence(rng):
    p, q, a0, m = rng.randint(2, 5), rng.randint(-3, 7), rng.randint(0, 9), rng.choice([97, 1000, 10007])
    name = "nth_term"
    spec = (f"def {name}(n: int) -> int: a(0) = {a0}, a(n) = ({p} * a(n-1) + {q}) mod {m}; return a(n) for n >= 0 "
            "(n can be up to 100000).")
    def ref(n):
        a = a0
        for _ in range(n):
            a = (p * a + q) % m
        return a
    return name, spec, ref, (lambda r, h: (r.randint(0, 100000 if h else 20),))


@template
def count_long_words(rng):
    L = rng.randint(2, 5)
    name = "count_long_words"
    spec = (f"def {name}(s: str) -> int: number of words (maximal runs of non-space characters) in s "
            f"that are strictly longer than {L} characters.")
    return name, spec, (lambda s: sum(1 for w in s.split() if len(w) > L)), (lambda r, h: (_rand_str(r, h),))


@template
def balanced(rng):
    pairs = rng.choice(["()", "()[]", "()[]{}"])
    name = "is_balanced"
    spec = (f"def {name}(s: str) -> bool: True iff the brackets {' '.join(pairs[i:i+2] for i in range(0, len(pairs), 2))} "
            "in s are balanced and properly nested; all other characters are ignored.")
    def ref(s):
        st, close = [], {pairs[i + 1]: pairs[i] for i in range(0, len(pairs), 2)}
        for ch in s:
            if ch in pairs[::2]:
                st.append(ch)
            elif ch in close:
                if not st or st.pop() != close[ch]:
                    return False
        return not st
    return name, spec, ref, (lambda r, h: (_rand_str(r, h, pairs + "a"),))


@template
def merge_intervals(rng):
    name = "merge_intervals"
    touch = rng.random() < 0.5
    spec = (f"def {name}(iv: list[list[int]]) -> list[list[int]]: merge overlapping intervals [a, b] (a <= b)"
            + (" -- intervals that only touch (b == next a) also merge" if touch else
               " -- intervals that only touch (b == next a) do NOT merge")
            + "; return them sorted by start.")
    def ref(iv):
        out = []
        for a, b in sorted(map(list, iv)):
            if out and (a < out[-1][1] or (touch and a == out[-1][1])):
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out
    def args(r, h):
        iv = []
        for _ in range(r.randint(0, 25 if h else 5)):
            a = r.randint(0, 50)
            iv.append([a, a + r.randint(0, 10)])
        return (iv,)
    return name, spec, ref, args


@template
def kth_distinct(rng):
    name = "kth_smallest_distinct"
    spec = (f"def {name}(xs: list[int], k: int) -> int: the k-th smallest DISTINCT value in xs (k starts at 1); "
            "return -1 if there are fewer than k distinct values.")
    def ref(xs, k):
        d = sorted(set(xs))
        return d[k - 1] if 1 <= k <= len(d) else -1
    return name, spec, ref, (lambda r, h: (_rand_list(r, h, -5, 5), r.randint(1, 4)))


@template
def caesar_decode(rng):
    k = rng.randint(1, 25)
    name = "decode"
    spec = (f"def {name}(s: str) -> str: s was encoded by shifting every lowercase letter forward by {k} "
            "(wrapping z to a); other characters unchanged. Return the original text.")
    def ref(s):
        return "".join(chr((ord(c) - 97 - k) % 26 + 97) if "a" <= c <= "z" else c for c in s)
    return name, spec, ref, (lambda r, h: (_rand_str(r, h, string.ascii_lowercase + " .!"),))


@template
def digits_product(rng):
    skip0 = rng.random() < 0.5
    name = "digit_product"
    spec = (f"def {name}(n: int) -> int: product of the decimal digits of abs(n)"
            + (", ignoring zero digits (return 1 if all digits are zero)" if skip0 else "") + ".")
    def ref(n):
        p = 1
        for d in str(abs(n)):
            if skip0 and d == "0":
                continue
            p *= int(d)
        return p
    return name, spec, ref, (lambda r, h: (r.randint(-10**12, 10**12) if h else r.randint(0, 9999),))


def make_task(rng, hard=False, n_public=5, n_hidden=25):
    t = rng.choice(TEMPLATES)
    name, spec, ref, gen = t(rng)
    def cases(n, h):
        out = []
        for _ in range(n):
            args = gen(rng, h)
            out.append([list(args), ref(*[a.copy() if isinstance(a, list) else a for a in args])])
        return out
    public = cases(n_public, False)
    hidden = cases(n_hidden // 2, False) + cases(n_hidden - n_hidden // 2, hard)
    shown = "\n".join(f"  {name}({', '.join(map(repr, a))}) == {e!r}" for a, e in public)
    task = (f"Write a Python function.\n{spec}\nExamples:\n{shown}\n"
            "Reply with only one python code block defining the function (standard library only).")
    return {"template": t.__name__, "fn": name, "task": task, "public": public, "hidden": hidden}


def sample_code_tasks(n, seed, hard=False):
    rng = random.Random(f"code:{seed}:{hard}")
    return [make_task(rng, hard) for _ in range(n)]


# --- oracle: run a candidate function against tests in the sandbox -----------

_FN_RUNNER = r'''
import json, sys, copy
req = json.loads(sys.stdin.read())
out = []
try:
    ns = {}
    exec(compile(req["code"], "<candidate>", "exec"), ns)
    fn = ns[req["fn"]]
except Exception as e:
    sys.stdout.write(json.dumps({"error": "load: %s: %s" % (type(e).__name__, str(e)[:200]), "rows": None}))
    sys.exit(0)
for args, expected in req["tests"]:
    try:
        got = fn(*copy.deepcopy(args))
        ok = json.loads(json.dumps(got)) == expected
        out.append([ok, repr(got)[:200]])
    except Exception as e:
        out.append([False, "raised %s: %s" % (type(e).__name__, str(e)[:120])])
sys.stdout.write(json.dumps({"error": None, "rows": out}))
'''


def run_tests(code: str | None, fn: str, tests: list, timeout: float = 20.0) -> dict:
    """{"passed": k, "total": n, "error": str|None, "failures": [(args, expected, got)]}."""
    from sandbox import _spawn, static_check
    if not code:
        return {"passed": 0, "total": len(tests), "error": "no code", "failures": []}
    chk = static_check(code, required=(fn,))
    if not chk.ok:
        return {"passed": 0, "total": len(tests), "error": "static: " + chk.reason, "failures": []}
    res = _spawn(_FN_RUNNER, {"code": code, "fn": fn, "tests": tests}, timeout)
    if res is None:
        return {"passed": 0, "total": len(tests), "error": "runtime: crash/timeout", "failures": []}
    if res["rows"] is None:
        return {"passed": 0, "total": len(tests), "error": res["error"], "failures": []}
    fails = [(a, e, g) for (a, e), (ok, g) in zip(tests, res["rows"]) if not ok]
    return {"passed": len(tests) - len(fails), "total": len(tests), "error": None, "failures": fails}
