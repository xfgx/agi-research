"""
Follow-up to no_code_diag (run 47306071453): every reply without code was status=incomplete, reason=max_output_tokens,
with ALL output tokens spent on reasoning (16,384 by default; 40% still ran out at 32,000). When code came back, it
passed 35/37 and 46/48. Which cheap, family-independent remedy turns non-terminating reasoning into answers?

Arms on the same tasks (residual families @ seed 7000, 80 tasks):
  default          one call, default budget (the baseline, re-measured)
  retry3           up to 3 independent calls while the reply is incomplete (default budget)
  brief            one call with an instruction to keep reasoning short and to write a literal step-by-step
                   simulation of the specification when unsure (default budget)
  budget64k        one call with max_output_tokens=64000
Reports pass rate, replies with code, reasoning tokens spent per task, and a paired bootstrap CI vs default.

    python evals/budget_arms.py --out out/budget.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from no_code_diag import call                    # noqa: E402
from stats import paired_bootstrap               # noqa: E402

BRIEF = ("\n\nKeep your reasoning short. Do not re-verify the examples many times. If the rules are intricate, "
         "write a literal step-by-step simulation of the specification exactly as worded.")


def arm(client, model, t, name):
    if name == "default":
        rows = [call(client, model, t, None)]
    elif name == "retry3":
        rows = []
        for _ in range(3):
            rows.append(call(client, model, t, None))
            if rows[-1]["status"] != "incomplete":
                break
    elif name == "brief":
        rows = [call(client, model, dict(t, task=t["task"] + BRIEF), None)]
    elif name == "budget64k":
        rows = [call(client, model, t, 64000)]
    last = rows[-1]
    return {"pass": last["pass"], "has_code": last["has_code"], "calls": len(rows),
            "tokens": sum(r["output_tokens"] or 0 for r in rows), "template": t["template"],
            "kinds": [r["kind"] for r in rows]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", default="docs/results/active_query/families_residual2.json")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="out/budget.json")
    a = ap.parse_args()
    import adaption
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel
    model_name = AdaptionModel().model
    client = adaption.Adaption(timeout=900, max_retries=2)
    fams = CodeCurriculum(model=None, path=a.families).load().families
    tasks = [f.make_task(a.seed + i) for f in fams for i in range(a.n)]
    pool = ThreadPoolExecutor(a.workers)
    res, per = {"_meta": {"model": model_name, "tasks": len(tasks), "seed": a.seed}}, {}
    for name in ("default", "retry3", "brief", "budget64k"):
        rows = list(pool.map(lambda t: arm(client, model_name, t, name), tasks))
        per[name] = [float(r["pass"]) for r in rows]
        fam = {}
        for r in rows:
            d = fam.setdefault(r["template"], [0, 0]); d[0] += r["pass"]; d[1] += 1
        res[name] = {"pass": sum(per[name]) / len(rows), "with_code": sum(r["has_code"] for r in rows),
                     "calls_per_task": sum(r["calls"] for r in rows) / len(rows),
                     "tokens_per_task": sum(r["tokens"] for r in rows) / len(rows), "per_family": fam, "rows": rows}
        if name != "default":
            res[name]["vs_default"] = paired_bootstrap(per["default"], per[name])
        ci = res[name].get("vs_default")
        print(f"{name:<10} pass {res[name]['pass']:.0%} | with code {res[name]['with_code']}/{len(rows)} | "
              f"calls/task {res[name]['calls_per_task']:.2f} | tokens/task {res[name]['tokens_per_task']:.0f} | {fam}"
              + (f" | vs default {ci['diff']:+.3f} {tuple(round(x, 3) for x in ci['ci95'])}" if ci else ""), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
