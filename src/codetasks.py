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
    return make_template_task(rng.choice(TEMPLATES), rng, hard, n_public, n_hidden)


def make_template_task(t, rng, hard=False, n_public=5, n_hidden=25):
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


# --- hard templates: precise, unusual rules (where fluent models slip) --------

HARD_TEMPLATES = []


def hard_template(fn):
    HARD_TEMPLATES.append(fn)
    return fn


@hard_template
def stack_vm(rng):
    m = rng.choice([7, 10, 13, 100])
    name = "run_vm"
    spec = (f"def {name}(prog: str) -> list[int]: execute prog on an initially empty stack and return the final stack "
            "(bottom first). Characters: a digit d pushes d; 'd' duplicates the top; 's' swaps the top two; "
            f"'+' pops b then a and pushes (a + b) mod {m}; '-' pops b then a and pushes (a - b) mod {m}; "
            "'r' moves the BOTTOM element to the top; 'z' skips the NEXT character if the top is 0 (top not popped). "
            "Any instruction that needs more elements than the stack has is ignored; 'z' on an empty stack does nothing.")
    def ref(prog):
        st, i = [], 0
        while i < len(prog):
            c = prog[i]
            if c.isdigit():
                st.append(int(c))
            elif c == "d" and st:
                st.append(st[-1])
            elif c == "s" and len(st) >= 2:
                st[-1], st[-2] = st[-2], st[-1]
            elif c in "+-" and len(st) >= 2:
                b, a = st.pop(), st.pop()
                st.append((a + b) % m if c == "+" else (a - b) % m)
            elif c == "r" and st:
                st.append(st.pop(0))
            elif c == "z" and st and st[-1] == 0:
                i += 1
            i += 1
        return st
    return name, spec, ref, (lambda r, h: ("".join(r.choice("0123456789ds+-rz") for _ in range(r.randint(0, 40 if h else 10))),))


@hard_template
def multikey_sort(rng):
    name = "weird_sort"
    spec = (f"def {name}(words: list[str]) -> list[str]: sort by (1) number of vowels a,e,i,o,u DESCENDING, "
            "(2) then by the LAST character ascending (empty string counts as the smallest), "
            "(3) then by length ascending, (4) then alphabetically. Duplicates are kept.")
    def key(w):
        return (-sum(c in "aeiou" for c in w), w[-1:] , len(w), w)
    return name, spec, (lambda ws: sorted(ws, key=key)), (lambda r, h: (
        ["".join(r.choice("abeiouxyz") for _ in range(r.randint(0, 6))) for _ in range(r.randint(0, 30 if h else 6))],))


@hard_template
def odd_calendar(rng):
    months, days, leap_every = rng.choice([(13, 28, 4), (10, 36, 5), (12, 30, 6)])
    name = "weekday"
    spec = (f"def {name}(year: int, month: int, day: int) -> int: in a calendar with {months} months of {days} days, "
            f"every year divisible by {leap_every} (but not by {leap_every * 25}) has ONE extra day appended at the end "
            "of its last month. Weeks have 7 days, day 1 of month 1 of year 0 is weekday 0. Return the weekday (0-6) "
            "of the given date (year >= 0, 1 <= month, 1 <= day; inputs are valid dates).")
    def is_leap(y):
        return y % leap_every == 0 and y % (leap_every * 25) != 0
    def ref(y, mo, d):
        n = sum(months * days + (1 if is_leap(k) else 0) for k in range(y))
        return (n + (mo - 1) * days + (d - 1)) % 7
    def args(r, h):
        y = r.randint(0, 3000 if h else 30)
        mo = r.randint(1, months)
        mx = days + (1 if (mo == months and is_leap(y)) else 0)
        return (y, mo, r.randint(1, mx))
    return name, spec, ref, args


@hard_template
def custom_edit(rng):
    ins, dele, sub_v, sub_c = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 4)
    name = "edit_cost"
    spec = (f"def {name}(a: str, b: str) -> int: minimum cost to turn a into b with insert cost {ins}, delete cost {dele}, "
            f"and substitute cost {sub_v} if BOTH characters are vowels (aeiou) else {sub_c}; substituting a character "
            "by itself costs 0.")
    def ref(a, b):
        V = set("aeiou")
        dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            dp[i][0] = i * dele
        for j in range(len(b) + 1):
            dp[0][j] = j * ins
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                s = 0 if a[i-1] == b[j-1] else (sub_v if a[i-1] in V and b[j-1] in V else sub_c)
                dp[i][j] = min(dp[i-1][j] + dele, dp[i][j-1] + ins, dp[i-1][j-1] + s)
        return dp[-1][-1]
    return name, spec, ref, (lambda r, h: tuple("".join(r.choice("aeixyz") for _ in range(r.randint(0, 25 if h else 6))) for _ in range(2)))


@hard_template
def josephus_var(rng):
    name = "last_survivor"
    spec = (f"def {name}(n: int, k: int) -> int: people 1..n stand in a circle; counting starts at person 1. "
            "In round t (t = 1, 2, ...), count k + t - 1 people (the person where counting starts is counted as 1) "
            "and remove the last one counted; the next count starts at the person after the removed one. "
            "Return the number of the last remaining person (n >= 1, k >= 1).")
    def ref(n, k):
        people, idx, t = list(range(1, n + 1)), 0, 1
        while len(people) > 1:
            idx = (idx + k + t - 2) % len(people)
            people.pop(idx)
            t += 1
        return people[0]
    return name, spec, ref, (lambda r, h: (r.randint(1, 300 if h else 10), r.randint(1, 6)))


@hard_template
def swapped_precedence(rng):
    name = "evaluate"
    spec = (f"def {name}(expr: str) -> int: evaluate an expression of non-negative integers, '+', '*' and parentheses "
            "where '+' binds TIGHTER than '*' (so 2*3+4 = 2*(3+4) = 14). Spaces may appear anywhere. "
            "Both operators are left-associative.")
    def ref(e):
        toks = [c for c in e if c != " "]
        nums, i = [], 0
        out = []
        while i < len(toks):
            if toks[i].isdigit():
                j = i
                while j < len(toks) and toks[j].isdigit():
                    j += 1
                out.append("".join(toks[i:j])); i = j
            else:
                out.append(toks[i]); i += 1
        pos = [0]
        def atom():
            if out[pos[0]] == "(":
                pos[0] += 1; v = prod(); pos[0] += 1; return v
            v = int(out[pos[0]]); pos[0] += 1; return v
        def summ():
            v = atom()
            while pos[0] < len(out) and out[pos[0]] == "+":
                pos[0] += 1; v += atom()
            return v
        def prod():
            v = summ()
            while pos[0] < len(out) and out[pos[0]] == "*":
                pos[0] += 1; v *= summ()
            return v
        return prod()
    def gen_expr(r, depth):
        if depth == 0 or r.random() < 0.3:
            return str(r.randint(0, 9))
        if r.random() < 0.25:
            return "(" + gen_expr(r, depth - 1) + ")"
        return gen_expr(r, depth - 1) + r.choice(["+", "*", " + ", " * "]) + gen_expr(r, depth - 1)
    return name, spec, ref, (lambda r, h: (gen_expr(r, 5 if h else 3),))


def builtin_family_task(family: str, seed: int) -> dict:
    """One task of a hand-written template as a stand-alone family: "builtin:<template>" or "hard:<template>"."""
    kind, _, tname = family.partition(":")
    pool = {"builtin": TEMPLATES, "hard": HARD_TEMPLATES}[kind]
    t = next(t for t in pool if t.__name__ == tname)
    return make_template_task(t, random.Random(f"{family}:{seed}"), hard=True)


def sample_hard_code_tasks(n, seed, hard=True):
    rng = random.Random(f"codehard:{seed}:{hard}")
    out = []
    for _ in range(n):
        saved = TEMPLATES[:]
        TEMPLATES[:] = HARD_TEMPLATES
        try:
            out.append(make_task(rng, hard))
        finally:
            TEMPLATES[:] = saved
    return out
