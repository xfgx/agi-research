"""
Active clarification: a family-INDEPENDENT procedure that obtains EXTERNAL evidence.

Motivation (docs/results-self-verify.md): errors on the blind-spot families come from misreading the
specification, and a second reading by the same (or another) model repeats the misreading. What helped
in every experiment was an external signal. The cheapest honest external signal on a brand-new family
is to ASK the task owner a few questions: "what should f(x) return for this input?".

Arms, all on the SAME tasks, every arm repeated --repeats times:
  direct         one attempt from SPEC + public examples (no feedback)
  public_repair  + up to --rounds repairs against the public examples only (no new information)
  passive[k]     + k extra owner-labelled examples on RANDOM fuzzed inputs, then the same repair loop
  active[k]      write A and an independent literal B, fuzz the public examples, and ask the owner to
                 label up to k inputs where A and B DISAGREE (0 questions if they agree); then the
                 same repair loop over public + labelled examples
The owner is simulated by the family's reference function, called only on the queried inputs.
passive and active get the same label budget, so active - passive isolates "where to ask".
Queried inputs that coincide with hidden-test inputs are dropped, so grading stays on unseen inputs.
Hidden tests are used only for the final grade. Claims use a paired bootstrap CI over tasks
(per-task score = mean over repeats), src/stats.py.

    python evals/active_query.py --families docs/results/transfer/code_families_6.json --n-test 12 \
        --repeats 3 --k 3 --out out/aq.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from sandbox import _spawn, static_check         # noqa: E402
from self_verify import NAIVE, SYSTEM, fuzz_inputs, outputs   # noqa: E402
from stats import paired_bootstrap               # noqa: E402

_ORACLE_RUNNER = r'''
import json, sys, copy
req = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(req["code"], "<family>", "exec"), ns)
    ref = ns["reference"]
except Exception as e:
    sys.stdout.write(json.dumps({"error": str(e)[:200], "rows": None})); sys.exit(0)
rows = []
for args in req["inputs"]:
    try:
        rows.append([args, json.loads(json.dumps(ref(*copy.deepcopy(args))))])
    except Exception:
        rows.append(None)          # the owner declines invalid inputs
sys.stdout.write(json.dumps({"error": None, "rows": rows}))
'''


def owner_labels(family_code, inputs):
    """Labels from the task owner (the family's reference). Invalid inputs are dropped."""
    if not inputs or not static_check(family_code, required=("reference",)).ok:
        return []
    r = _spawn(_ORACLE_RUNNER, {"code": family_code, "inputs": inputs}, 30.0)
    return [row for row in (r or {}).get("rows") or [] if row is not None]


def _seed(t):
    return zlib.crc32(t["task"].encode())   # stable across processes, unlike hash()


def _key(args):
    return json.dumps(args, sort_keys=True)


def fresh(inputs, t, k):
    """Up to k distinct inputs that are neither public nor hidden-test inputs."""
    seen = {_key(a) for a, _ in t["public"]} | {_key(a) for a, _ in t["hidden"]}
    out = []
    for x in inputs:
        if _key(x) not in seen:
            seen.add(_key(x))
            out.append(x)
        if len(out) == k:
            break
    return out


def _show(fn, rows):
    return "\n".join(f"  {fn}({', '.join(map(repr, a))}) == {e!r}" for a, e in rows)


def repair(model, t, msgs, out, tests, rounds):
    """Fix against the given (public / owner-labelled) tests; never against hidden tests."""
    code = extract_code(out)
    for _ in range(rounds):
        res = run_tests(code, t["fn"], tests)
        if res["passed"] == res["total"]:
            break
        fb = res["error"] or "\n".join(f"- {t['fn']}({', '.join(map(repr, a))}) should be {e!r}, got {g}"
                                       for a, e, g in res["failures"][:3])
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": f"Your function fails these confirmed examples:\n{fb}\n"
                                             "Fix it. Reply with only the code block."}]
        out = model.generate(SYSTEM, msgs) or ""
        code = extract_code(out) or code
    return code


def _grade(t, code, **extra):
    hid = run_tests(code, t["fn"], t["hidden"])
    return {"hidden_pass": hid["passed"] == hid["total"], **extra}


def arm_direct(model, t):
    return _grade(t, extract_code(model.generate(SYSTEM, [{"role": "user", "content": t["task"]}]) or ""),
                  queries=0)


def arm_public_repair(model, t, rounds):
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    return _grade(t, repair(model, t, msgs, out, t["public"], rounds), queries=0)


def arm_passive(model, t, family_code, k, rounds):
    fz = fuzz_inputs(t["public"], n=40, seed=_seed(t) + 1)
    random.Random(0).shuffle(fz)
    labels = owner_labels(family_code, fresh(fz, t, k))
    task = t["task"] + (f"\nMore examples confirmed by the task author:\n{_show(t['fn'], labels)}" if labels else "")
    msgs = [{"role": "user", "content": task}]
    out = model.generate(SYSTEM, msgs) or ""
    return _grade(t, repair(model, t, msgs, out, t["public"] + labels, rounds), queries=len(labels))


def arm_active(model, t, family_code, k, rounds):
    msgs = [{"role": "user", "content": t["task"]}]
    out = model.generate(SYSTEM, msgs) or ""
    a = extract_code(out)
    b = extract_code(model.generate(SYSTEM, [{"role": "user", "content": t["task"] + "\n\n" + NAIVE}]) or "")
    fz = fuzz_inputs(t["public"], n=40, seed=_seed(t))
    oa, ob = outputs(a, t["fn"], fz), outputs(b, t["fn"], fz)
    asked = [x for x, ya, yb in zip(fz, oa, ob) if ya != yb] if (oa is not None and ob is not None) else []
    labels = owner_labels(family_code, fresh(asked, t, k))
    if labels:
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": "You asked the task author about inputs where two readings of the "
                                             f"specification disagree. The author answered:\n{_show(t['fn'], labels)}\n"
                                             "Re-read the specification in the light of these answers and reply with "
                                             "only the corrected final function in one python code block."}]
        out = model.generate(SYSTEM, msgs) or out
    return _grade(t, repair(model, t, msgs, out, t["public"] + labels, rounds), queries=len(labels))


def summarize(rows_by_arm, tasks, repeats):
    """rows_by_arm[arm][r][i] -> per-arm pass, run-to-run spread, CI vs direct and vs public_repair."""
    per_task = {arm: [sum(rr[i]["hidden_pass"] for rr in runs) / repeats for i in range(len(tasks))]
                for arm, runs in rows_by_arm.items()}
    res = {}
    for arm, runs in rows_by_arm.items():
        per_run = [sum(r["hidden_pass"] for r in rr) / len(rr) for rr in runs]
        fam = {}
        for t, s in zip(tasks, per_task[arm]):
            d = fam.setdefault(t["template"], [0.0, 0]); d[0] += s; d[1] += 1
        res[arm] = {"pass": sum(per_task[arm]) / len(tasks), "per_run": per_run,
                    "queries_per_task": sum(r["queries"] for rr in runs for r in rr) / (len(tasks) * repeats),
                    "per_family": {k: round(v[0] / v[1], 3) for k, v in fam.items()}}
        for base in ("direct", "public_repair") + tuple(b for b in per_task if b.startswith("passive")):
            if arm != base and base in per_task and not (arm.startswith("passive") and base.startswith("passive")):
                res[arm][f"vs_{base}"] = paired_bootstrap(per_task[base], per_task[arm])
    res["_per_task"] = {arm: [round(s, 4) for s in v] for arm, v in per_task.items()}   # for later re-analysis
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", required=True)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=3, help="owner-label budget per task")
    ap.add_argument("--rounds", type=int, default=2, help="repair rounds (all feedback arms)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--max-calls", type=int, default=4000, help="hard cap on model calls for the whole run")
    ap.add_argument("--out", default="out/aq.json")
    a = ap.parse_args()
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel, BudgetedModel
    model = BudgetedModel(AdaptionModel(), max_calls=a.max_calls)
    cur = CodeCurriculum(model=model, path=a.families).load()
    tasks, codes = [], []
    for f in cur.families:
        for i in range(a.n_test):
            tasks.append(f.make_task(a.seed + i)); codes.append(f.code)
    arms = {"direct": lambda t, c: arm_direct(model, t),
            "public_repair": lambda t, c: arm_public_repair(model, t, a.rounds),
            f"passive[{a.k}]": lambda t, c: arm_passive(model, t, c, a.k, a.rounds),
            f"active[{a.k}]": lambda t, c: arm_active(model, t, c, a.k, a.rounds)}
    pool = ThreadPoolExecutor(a.workers)
    rows = {arm: [] for arm in arms}
    for r in range(a.repeats):
        for arm, fn in arms.items():
            rr = list(pool.map(fn, tasks, codes))
            rows[arm].append(rr)
            print(f"repeat {r} {arm:<14} {sum(x['hidden_pass'] for x in rr) / len(rr):.0%}", flush=True)
    res = summarize(rows, tasks, a.repeats)
    res["_meta"] = {"tasks": len(tasks), "repeats": a.repeats, "k": a.k, "rounds": a.rounds,
                    "model_calls": getattr(model, "calls", None),
                    "model_failures": getattr(model.inner, "failures", None) if hasattr(model, "inner") else None}
    for arm, v in res.items():
        if arm.startswith("_"):
            continue
        ci = {b: (round(v[b]["diff"], 3), tuple(round(x, 3) for x in v[b]["ci95"])) for b in v if b.startswith("vs_")}
        print(f"{arm:<14} {v['pass']:.1%} runs={[round(x, 2) for x in v['per_run']]} "
              f"q/task={v['queries_per_task']:.2f} {ci}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
