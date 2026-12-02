"""
Stage 7 evaluation: learned thinking-mode orchestrator vs fixed policies.

Training stream (with oracle feedback) -> the orchestrator learns which mode is
cheapest-but-reliable per task structure. Test stream (fresh tasks, no
feedback) compares: always-direct, always-code, orchestrator. Every policy uses a
verified skill first when one fires, so the comparison isolates the mode choice
for tasks WITHOUT a skill.

    python evals/orchestrator_eval.py                          # offline mock
    python evals/orchestrator_eval.py --model adaption --n-train 4 --n-test 6 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from learner import lenient                                   # noqa: E402
from orchestrator import Orchestrator                         # noqa: E402
from program_skills import ProgramSkill, ProgramSkillLibrary  # noqa: E402
from task_families import register_family, sample             # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2")
INSTR = "Solve the task. Reply with only the final answer, nothing else."
NO_SKILL = ["letter_count", "reverse_string", "sort_numbers", "digit_sum", "caesar_shift",
            "run_length", "count_vowels"]


def live_modes():
    import adaption
    c = adaption.Adaption(timeout=900, max_retries=2)

    def ask(task, tools=None):
        t0 = time.time()
        kw = {"tools": tools} if tools else {}
        try:
            r = c.responses.create(model="deepseek-v4-flash", instructions=INSTR,
                                   input=[{"role": "user", "content": task}], **kw)
            u = getattr(r, "usage", None)
            return r.output_text or "", float(getattr(u, "cost", 0) or 0), time.time() - t0
        except Exception:
            return "", 0.0, time.time() - t0
    return {"code": lambda t: ask(t, [{"type": "code_execution"}]), "direct": lambda t: ask(t)}


def mock_modes():
    # direct: right only on short inputs, cheap; code: always right, pricier
    def direct(t):
        return ("", 0.001, 1.0) if len(t) > 90 else (None, 0.001, 1.0)
    return {"code": lambda t: ("__GOLD__", 0.002, 2.0), "direct": direct}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--n-train", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.model == "adaption":
        for f in json.load(open(os.path.join(RES, "families.json"), encoding="utf-8")):
            register_family(f["name"], f["code"])
        lib = ProgramSkillLibrary(skills=[ProgramSkill(**s) for s in json.load(
            open(os.path.join(RES, "skills.json"), encoding="utf-8"))["skills"]])
        modes = live_modes()
    else:
        lib, modes = ProgramSkillLibrary(), mock_modes()
    fams = NO_SKILL + sorted({s.family for s in lib.skills})

    def stream(seed, n):   # half easy, half hard
        return [(f, t, g) for f in fams for hard in (False, True) for t, g in sample(f, n // 2, seed, hard=hard)]
    train, test = stream(9000, args.n_train), stream(9100, args.n_test)

    gold_of = {t: g for _, t, g in train + test}

    def wrap(fn):   # mock "__GOLD__"/None sentinels -> answers
        def f(t):
            a, c, s = fn(t)
            return (gold_of[t] if a in ("__GOLD__", None) and args.model == "mock" else a), c, s
        return f
    modes = {k: wrap(v) for k, v in modes.items()}
    orch = Orchestrator(library=lib, modes=modes)
    # training: sequential per signature so exploration counts are respected
    for f, t, g in train:
        orch.run(t, check=lambda a, g=g: lenient([a], [g]) == 1.0)

    def evaluate(policy):
        def one(x):
            f, t, g = x
            ans, skill = lib.solve(t)
            if ans is not None:
                return lenient([ans], [g]) == 1.0, 0.0, 0.0, "skill"
            mode = policy if policy != "orchestrator" else orch.exploit(__import__("orchestrator").signature(t))
            a, c, s = modes[mode](t)
            return lenient([a], [g]) == 1.0, c, s, mode
        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(ex.map(one, test))
        n = len(rows)
        return {"accuracy": sum(r[0] for r in rows) / n, "cost": sum(r[1] for r in rows),
                "secs_per_task": sum(r[2] for r in rows) / n,
                "modes": {m: sum(1 for r in rows if r[3] == m) for m in ("skill", "code", "direct")}}

    res = {p: evaluate(p) for p in ("direct", "code", "orchestrator")}
    for p, r in res.items():
        print(f"{p:<13} acc {r['accuracy']:.0%}  cost {r['cost']:.4f}  secs/task {r['secs_per_task']:.1f}  modes {r['modes']}")
    policy = {}
    for (sig, m), v in orch.stats.items():
        policy.setdefault(sig, {})[m] = f"{v[1]}/{v[0]} ok, cost {v[2] / v[0]:.5f}"
    if args.out:
        json.dump({"results": res, "stats": {f"{s}|{m}": v for (s, m), v in orch.stats.items()}},
                  open(args.out, "w"), indent=2)
    o, d, c = res["orchestrator"], res["direct"], res["code"]
    ok = o["accuracy"] >= max(d["accuracy"], c["accuracy"]) - 0.02 and o["cost"] <= max(d["cost"], c["cost"])
    print("orchestrator within 2pp of the best fixed policy at no higher cost:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
