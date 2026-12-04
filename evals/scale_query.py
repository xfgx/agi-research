"""
Scale probing: do the residual errors only appear on LARGE inputs, and does asking about large inputs fix them?

Follow-up to docs/results-active-query.md. All owner questions there were about small inputs (mutated from the easy
public examples), while half of the hidden tests use large inputs. Unverified hypothesis: the remaining errors are
scale errors (timeouts, rare branches). This eval (1) records WHERE the final code fails (easy vs hard hidden tests;
wrong / raise / timeout) and (2) adds two family-independent arms that probe at scale:

  public_repair      repair against the public examples (the baseline to beat)
  scale_passive[k]   + owner labels on k inputs obtained by SCALING UP the public examples (longer lists,
                     larger numbers); the owner declines inputs its reference cannot answer in time
  scale_active[k]    write A and a literal B; run both on scaled inputs; ask the owner only where they disagree
                     or where A raises/times out while B answers (<= k)
Repair feedback in every arm names the failing input and whether the code was wrong, raised, or timed out
(per-input time limit). Hidden tests are used only for grading and diagnostics; queried inputs never coincide with
public or hidden inputs.

    python evals/scale_query.py --families docs/results/active_query/families_residual2.json --n-test 40 \
        --repeats 3 --k 6 --seed 9000 --out out/scale.json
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

from active_query import _seed, _show, fresh     # noqa: E402
from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from sandbox import _spawn, static_check         # noqa: E402
from self_verify import NAIVE, SYSTEM            # noqa: E402
from stats import paired_bootstrap               # noqa: E402

PER_CALL = 2.0       # seconds per input (scaled probes and repair feedback)
GRADE_CALL = 4.0     # seconds per hidden test in the diagnostic pass (below the 5 s CPU cap per child)

_TIMED_RUNNER = r'''
import json, sys, copy, signal
req = json.loads(sys.stdin.read())
class _T(Exception):
    pass
def _alarm(*a):
    raise _T()
signal.signal(signal.SIGALRM, _alarm)
ns = {}
try:
    exec(compile(req["code"], "<c>", "exec"), ns)
    fn = ns[req["fn"]]
except Exception as e:
    sys.stdout.write(json.dumps({"error": str(e)[:200], "outs": None})); sys.exit(0)
outs = []
for args in req["inputs"]:
    signal.setitimer(signal.ITIMER_REAL, req["per"])
    try:
        outs.append(["ok", json.loads(json.dumps(fn(*copy.deepcopy(args))))])
    except _T:
        outs.append(["timeout", None])
    except Exception as e:
        outs.append(["raise", type(e).__name__])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
sys.stdout.write(json.dumps({"error": None, "outs": outs}))
'''


def timed_outputs(code, fn, inputs, per=PER_CALL):
    """[[status, value], ...] per input (ok / raise / timeout / killed), or None if the code does not load.
    Each input runs in its OWN child: the sandbox caps CPU at 5 s per child (RLIMIT_CPU), so running all inputs in
    one child made a few slow inputs kill the whole batch (bug in run 47167712967, reported as 'load_error')."""
    if not code or not inputs or not static_check(code, required=(fn,)).ok:
        return None
    outs = []
    for x in inputs:
        r = _spawn(_TIMED_RUNNER, {"code": code, "fn": fn, "inputs": [x], "per": per}, per + 15)
        if r is not None and r["outs"] is None:
            return None                                   # genuinely does not load
        outs.append(["killed", None] if r is None else r["outs"][0])   # CPU/memory limit or crash
    return outs


def owner_scaled(family_code, inputs, per=PER_CALL):
    """Owner labels via the family reference; inputs it cannot answer in time (or rejects) are declined."""
    if not inputs or not static_check(family_code, required=("reference",)).ok:
        return []
    outs = _owner(family_code, inputs, per)
    return [[x, o[1]] for x, o in zip(inputs, outs or []) if o[0] == "ok"]


def _owner(family_code, inputs, per):
    return timed_outputs(family_code, "reference", inputs, per)


def _grow(v, rng, f):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return rng.randint(v, max(v, min(v * f, 300000))) if v > 0 else v
    if isinstance(v, str):
        alpha = v or "ab"
        return "".join(rng.choice(alpha) for _ in range(min(max(len(v), 1) * f, 2000)))
    if isinstance(v, list):
        if not v:
            return []
        n = min(max(len(v), 1) * rng.choice([3, 10, 30]), 300)
        return [_grow(rng.choice(v), rng, rng.choice([1, f])) if rng.random() < 0.5 else copy.deepcopy(rng.choice(v))
                for _ in range(n)]
    return copy.deepcopy(v)


def scale_inputs(public, n=24, seed=0):
    """Family-independent: scale up the public examples' arguments by factors 10..3000."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        args, _ = rng.choice(public)
        f = rng.choice([10, 100, 1000, 3000])
        out.append([_grow(a, rng, f) for a in args])
    return out


def _fmt(fn, args, exp, got):
    s = f"{fn}({', '.join(map(repr, args))})"
    s = s if len(s) < 400 else s[:400] + " ...)"
    return f"- {s} should be {exp!r}" + (f" (shortened), got {got}" if len(s) >= 400 else f", got {got}")


def check(code, fn, tests, per=PER_CALL):
    """Failures as (args, expected, got-description) using per-input time limits."""
    if not code:
        return [(None, None, "no python code block found")]
    chk = static_check(code, required=(fn,))
    if not chk.ok:                       # give the real reason, as run_tests does (e.g. a disallowed import)
        return [(None, None, "static check failed: " + chk.reason)]
    outs = timed_outputs(code, fn, [a for a, _ in tests], per)
    if outs is None:
        return [(None, None, "the code raises while loading (definitions must run without error)")]
    fails = []
    for (a, e), (st, v) in zip(tests, outs):
        if st == "ok" and v == e:
            continue
        got = (repr(v) if st == "ok" else f"raised {v}" if st == "raise" else
               f"timed out (> {per:.0f} s)" if st == "timeout" else "was killed (CPU or memory limit)")
        fails.append((a, e, got))
    return fails


def repair(model, t, msgs, out, tests, rounds):
    code = extract_code(out)
    for _ in range(rounds):
        fails = check(code, t["fn"], tests)
        if not fails:
            break
        fb = fails[0][2] if fails[0][0] is None else "\n".join(_fmt(t["fn"], a, e, g) for a, e, g in fails[:3])
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": f"Your function fails these confirmed examples:\n{fb}\n"
                                             "Fix it (it must be correct and fast enough for large inputs). "
                                             "Reply with only the code block."}]
        out = model.generate(SYSTEM, msgs) or ""
        code = extract_code(out) or code
    return code


def diagnose(t, code):
    """Official grade (run_tests, as in earlier runs) + where/how the final code fails on the hidden tests."""
    hid = run_tests(code, t["fn"], t["hidden"])
    n_easy = t.get("n_easy", len(t["hidden"]) // 2)
    outs = timed_outputs(code, t["fn"], [a for a, _ in t["hidden"]], GRADE_CALL)
    d = {"hidden_pass": hid["passed"] == hid["total"]}
    if outs is None:
        d.update(load_error=True, easy_ok=False, hard_ok=False, wrong=0, raised=0, timeout=0)
        return d
    kinds = []
    for (a, e), (st, v) in zip(t["hidden"], outs):
        kinds.append("ok" if st == "ok" and v == e else ("wrong" if st == "ok" else
                     "timeout" if st in ("timeout", "killed") else st))
    d.update(load_error=False, easy_ok=all(k == "ok" for k in kinds[:n_easy]),
             hard_ok=all(k == "ok" for k in kinds[n_easy:]),
             wrong=kinds.count("wrong"), raised=kinds.count("raise"), timeout=kinds.count("timeout"))
    return d


def arm_public_repair(model, t, family_code, k, rounds):
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    return {**diagnose(t, repair(model, t, msgs, out, t["public"], rounds)), "queries": 0}


def arm_scale_passive(model, t, family_code, k, rounds):
    cand = fresh(scale_inputs(t["public"], seed=_seed(t) + 1), t, 3 * k)
    labels = owner_scaled(family_code, cand)[:k]
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    return {**diagnose(t, repair(model, t, msgs, out, t["public"] + labels, rounds)), "queries": len(labels)}


def arm_scale_active(model, t, family_code, k, rounds):
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    a = extract_code(out)
    b = extract_code(model.generate(SYSTEM, [{"role": "user", "content": t["task"] + "\n\n" + NAIVE}]) or "")
    probes = fresh(scale_inputs(t["public"], seed=_seed(t)), t, 24)
    oa, ob = timed_outputs(a, t["fn"], probes), timed_outputs(b, t["fn"], probes)
    asked = []
    if oa is not None and ob is not None:
        for x, ya, yb in zip(probes, oa, ob):
            if (ya[0] == yb[0] == "ok" and ya[1] != yb[1]) or (ya[0] != "ok" and yb[0] == "ok"):
                asked.append(x)
    labels = owner_scaled(family_code, asked[:k])
    return {**diagnose(t, repair(model, t, msgs, out, t["public"] + labels, rounds)), "queries": len(labels)}


ARMS = {"public_repair": arm_public_repair, "scale_passive": arm_scale_passive, "scale_active": arm_scale_active}


def summarize(rows_by_arm, tasks, repeats):
    per_task = {arm: [sum(rr[i]["hidden_pass"] for rr in runs) / repeats for i in range(len(tasks))]
                for arm, runs in rows_by_arm.items()}
    res = {}
    for arm, runs in rows_by_arm.items():
        flat = [r for rr in runs for r in rr]
        fails = [r for r in flat if not r["hidden_pass"]]
        fam = {}
        for t, s in zip(tasks, per_task[arm]):
            d = fam.setdefault(t["template"], [0.0, 0]); d[0] += s; d[1] += 1
        res[arm] = {"pass": sum(per_task[arm]) / len(tasks),
                    "per_run": [sum(r["hidden_pass"] for r in rr) / len(rr) for rr in runs],
                    "queries_per_task": sum(r["queries"] for r in flat) / len(flat),
                    "per_family": {k: round(v[0] / v[1], 3) for k, v in fam.items()},
                    "failures": {"n": len(fails),
                                 "easy_failed": sum(1 for r in fails if not r["easy_ok"]),
                                 "hard_only": sum(1 for r in fails if r["easy_ok"] and not r["hard_ok"]),
                                 "load_error": sum(1 for r in fails if r["load_error"]),
                                 "with_timeout": sum(1 for r in fails if r["timeout"]),
                                 "with_wrong": sum(1 for r in fails if r["wrong"]),
                                 "with_raise": sum(1 for r in fails if r["raised"])}}
        if arm != "public_repair" and "public_repair" in per_task:
            res[arm]["vs_public_repair"] = paired_bootstrap(per_task["public_repair"], per_task[arm])
    if "scale_active" in per_task and "scale_passive" in per_task:
        res["scale_active"]["vs_scale_passive"] = paired_bootstrap(per_task["scale_passive"], per_task["scale_active"])
    res["_per_task"] = {arm: [round(s, 4) for s in v] for arm, v in per_task.items()}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", required=True)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--max-calls", type=int, default=4000)
    ap.add_argument("--out", default="out/scale.json")
    a = ap.parse_args()
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel, BudgetedModel
    model = BudgetedModel(AdaptionModel(), max_calls=a.max_calls)
    cur = CodeCurriculum(model=model, path=a.families).load()
    tasks, codes = [], []
    for f in cur.families:
        for i in range(a.n_test):
            tasks.append(f.make_task(a.seed + i)); codes.append(f.code)
    pool = ThreadPoolExecutor(a.workers)
    rows = {arm: [] for arm in ARMS}
    for r in range(a.repeats):
        for arm, fn in ARMS.items():
            rr = list(pool.map(lambda t, c, fn=fn: fn(model, t, c, a.k, a.rounds), tasks, codes))
            rows[arm].append(rr)
            print(f"repeat {r} {arm:<14} {sum(x['hidden_pass'] for x in rr) / len(rr):.0%}", flush=True)
    res = summarize(rows, tasks, a.repeats)
    res["_meta"] = {"tasks": len(tasks), "repeats": a.repeats, "k": a.k, "rounds": a.rounds, "seed": a.seed,
                    "model_calls": model.calls, "model_failures": getattr(model.inner, "failures", None)}
    for arm, v in res.items():
        if not arm.startswith("_"):
            ci = {b: (round(v[b]["diff"], 3), tuple(round(x, 3) for x in v[b]["ci95"])) for b in v if b.startswith("vs_")}
            print(f"{arm:<14} {v['pass']:.1%} runs={[round(x, 2) for x in v['per_run']]} "
                  f"q/task={v['queries_per_task']:.2f} fails={v['failures']} {ci}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
