"""
Self-verification: a family-INDEPENDENT procedure (no hidden tests, no memory).

  1. write solution A for the spec
  2. separately write B: a slow, literal, "obviously correct" simulation of the spec
  3. fuzz: mutate the public examples' arguments into ~40 new inputs, run A and B
  4. on any disagreement show the model the inputs and both outputs, ask it to decide
     per the spec and return the corrected function; repeat (bounded)
The hidden tests are used ONLY for the final grade. Because nothing here depends on
the task family, the procedure applies unchanged to brand-new families.

    python evals/self_verify.py --families docs/results/transfer/code_families_6.json --n-test 12 --out out/sv.json
    python evals/self_verify.py ... --b-model glm-5.2,qwen3.5-397b     # cross-model B (decorrelated errors)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from code_curriculum import CodeCurriculum      # noqa: E402
from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from sandbox import _spawn, static_check         # noqa: E402

SYSTEM = "You are an expert Python programmer. Follow the requested output format exactly."
NAIVE = ("Write a SECOND, independent implementation of the same specification: as slow and literal as you like, "
         "simulating the described process step by step exactly as worded, with no clever shortcuts. "
         "Same function name and signature. Reply with only one python code block.")

_OUT_RUNNER = r'''
import json, sys, copy
req = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(req["code"], "<c>", "exec"), ns)
    fn = ns[req["fn"]]
except Exception as e:
    sys.stdout.write(json.dumps({"error": str(e)[:200], "outs": None})); sys.exit(0)
outs = []
for args in req["inputs"]:
    try:
        outs.append(["ok", json.loads(json.dumps(fn(*copy.deepcopy(args))))])
    except Exception as e:
        outs.append(["raise", type(e).__name__])
sys.stdout.write(json.dumps({"error": None, "outs": outs}))
'''


def outputs(code, fn, inputs):
    if not code or not static_check(code, required=(fn,)).ok:
        return None
    r = _spawn(_OUT_RUNNER, {"code": code, "fn": fn, "inputs": inputs}, 20.0)
    return None if (r is None or r["outs"] is None) else r["outs"]


def _mutate(v, rng, pool):
    if isinstance(v, bool):
        return not v if rng.random() < 0.5 else v
    if isinstance(v, int):
        r = rng.random()
        if r < 0.4:
            return v + rng.randint(-3, 3)
        if r < 0.7 and pool["ints"]:
            return rng.choice(pool["ints"])
        lo, hi = min(pool["ints"] + [0]), max(pool["ints"] + [1])
        return rng.randint(lo - 5, 2 * hi + 5)
    if isinstance(v, str):
        alpha = pool["chars"] or "ab"
        s = list(v)
        for _ in range(rng.randint(1, 4)):
            op = rng.random()
            if op < 0.4 or not s:
                s.insert(rng.randint(0, len(s)), rng.choice(alpha))
            elif op < 0.7:
                s[rng.randrange(len(s))] = rng.choice(alpha)
            else:
                s.pop(rng.randrange(len(s)))
        return "".join(s)
    if isinstance(v, list):
        out = [_mutate(x, rng, pool) if rng.random() < 0.3 else copy.deepcopy(x) for x in v]
        r = rng.random()
        if r < 0.3 and out:
            out.pop(rng.randrange(len(out)))
        elif r < 0.7 and v:
            out.insert(rng.randint(0, len(out)), _mutate(rng.choice(v), rng, pool))
        elif r < 0.8:
            out = []
        return out
    return copy.deepcopy(v)


def fuzz_inputs(public, n=40, seed=0):
    rng = random.Random(seed)
    pool = {"ints": [], "chars": ""}
    def scan(x):
        if isinstance(x, bool):
            return
        if isinstance(x, int):
            pool["ints"].append(x)
        elif isinstance(x, str):
            pool["chars"] += x
        elif isinstance(x, list):
            for y in x:
                scan(y)
    for args, _ in public:
        scan(args)
    pool["chars"] = "".join(sorted(set(pool["chars"])))
    out = []
    for _ in range(n):
        args, _ = rng.choice(public)
        out.append([_mutate(a, rng, pool) if rng.random() < 0.7 else copy.deepcopy(a) for a in args])
    return out


def self_verify(model, t, rounds=3, b_model=None):
    """b_model: a DIFFERENT model for the independent implementation B (decorrelated errors)."""
    b_model = b_model or model
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    a = extract_code(out)
    msgs.append({"role": "assistant", "content": out})
    b = extract_code(b_model.generate(SYSTEM, [{"role": "user", "content": t["task"] + "\n\n" + NAIVE}]) or "")
    fz = fuzz_inputs(t["public"], seed=hash(t["task"]) % 10**6)
    log = {"disagreements": []}
    for _ in range(rounds):
        oa, ob = outputs(a, t["fn"], fz), outputs(b, t["fn"], fz)
        if oa is None or ob is None:
            break
        diff = [(x, ya, yb) for x, ya, yb in zip(fz, oa, ob) if ya != yb]
        log["disagreements"].append(len(diff))
        if not diff:
            break
        shown = "\n".join(f"- {t['fn']}({', '.join(map(repr, x))}): version A -> {ya}, version B -> {yb}"
                          for x, ya, yb in diff[:4])
        msgs.append({"role": "user", "content":
                     "An independent literal implementation (B) disagrees with your function (A) on these inputs:\n"
                     f"{shown}\nDecide carefully from the specification which output is correct in each case, "
                     "then reply with only the corrected final function in one python code block."})
        out = model.generate(SYSTEM, msgs) or ""
        a = extract_code(out) or a
        msgs.append({"role": "assistant", "content": out})
    hid = run_tests(a, t["fn"], t["hidden"])
    return {"hidden_pass": hid["passed"] == hid["total"], **log}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", required=True)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--out", default="out/sv.json")
    ap.add_argument("--b-model", default="", help="comma-separated Adaption models for B (cross-model arms)")
    a = ap.parse_args()
    from model_port import AdaptionModel
    from code_learning import attempt
    model = AdaptionModel()
    cur = CodeCurriculum(model=model, path=a.families).load()
    test = [f.make_task(a.seed + i) for f in cur.families for i in range(a.n_test)]
    pool = ThreadPoolExecutor(a.workers)
    res = {}
    arms = [("direct", lambda t: attempt(model, t)), ("self_verify", lambda t: self_verify(model, t, a.rounds))]
    for bm in [x for x in a.b_model.split(",") if x]:
        other = AdaptionModel(model=bm)
        arms.append((f"cross_verify[{bm}]", lambda t, other=other: self_verify(model, t, a.rounds, b_model=other)))
    for arm, fn in arms:
        rows = list(pool.map(fn, test))
        per = {}
        for t, r in zip(test, rows):
            d = per.setdefault(t["template"], [0, 0]); d[0] += r["hidden_pass"]; d[1] += 1
        res[arm] = {"pass": sum(r["hidden_pass"] for r in rows) / len(rows), "per_family": per}
        if arm != "direct":
            res[arm]["tasks_with_disagreement"] = sum(1 for r in rows if r["disagreements"] and r["disagreements"][0] > 0)
        print(f"{arm:<12} {res[arm]['pass']:.0%}  {per}", flush=True)
    for arm in res:
        if arm != "direct":
            print(f"{arm}: tasks where A and B disagreed at first: {res[arm]['tasks_with_disagreement']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
