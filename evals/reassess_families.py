"""
Re-assess the family pool with complete replies, separating true blind spots from non-terminating reasoning.

Each task: up to 3 calls while the reply is incomplete (the remedy validated in run 47310563538). Per family we
report: complete-reply rate (first call and after retries), correctness AMONG complete replies, and the overall pass.
  true blind spot      correct-among-complete < 0.9 (the model answers, but wrongly)
  non-termination      first-call completion < 0.8 but correct-among-complete >= 0.9
  easy                 otherwise
Also lists the models AutoScientist can train (read-only call), to choose the Plan B student.

    python evals/reassess_families.py --families docs/results/weight_learning/families.json --n 20 --out out/reassess.json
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


def complete_call(client, model, t, tries=3):
    rows = []
    for _ in range(tries):
        rows.append(call(client, model, t, None))
        if rows[-1]["status"] != "incomplete":
            break
    return rows


def classify(first_complete, correct_complete):
    if correct_complete is not None and correct_complete < 0.9:
        return "true_blind_spot"
    if first_complete < 0.8:
        return "non_termination"
    return "easy"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="out/reassess.json")
    a = ap.parse_args()
    import adaption
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel
    model_name = AdaptionModel().model
    client = adaption.Adaption(timeout=900, max_retries=2)
    res = {"_meta": {"model": model_name, "seed": a.seed, "n": a.n}}
    try:
        res["_trainable_models"] = json.loads(json.dumps(client.autoscientist.list_models(), default=lambda o:
                                                         getattr(o, "__dict__", str(o))))
    except Exception as e:
        res["_trainable_models"] = f"unavailable: {type(e).__name__}"
    print("trainable models:", str(res["_trainable_models"])[:1500], flush=True)
    fams = CodeCurriculum(model=None, path=a.families).load().families
    tasks = [f.make_task(a.seed + i) for f in fams for i in range(a.n)]
    rows = list(ThreadPoolExecutor(a.workers).map(lambda t: complete_call(client, model_name, t), tasks))
    per = {}
    for t, rr in zip(tasks, rows):
        d = per.setdefault(t["template"], {"n": 0, "first_complete": 0, "complete": 0, "correct_complete": 0,
                                            "pass": 0, "calls": 0})
        last = rr[-1]
        d["n"] += 1; d["calls"] += len(rr)
        d["first_complete"] += rr[0]["status"] != "incomplete"
        d["complete"] += last["has_code"]
        d["correct_complete"] += last["has_code"] and last["pass"]
        d["pass"] += last["pass"]
    for name, d in per.items():
        fc = d["first_complete"] / d["n"]
        cc = d["correct_complete"] / d["complete"] if d["complete"] else None
        d.update(first_complete_rate=round(fc, 3), correct_among_complete=None if cc is None else round(cc, 3),
                 pass_rate=round(d["pass"] / d["n"], 3), kind=classify(fc, cc))
        print(f"{name:<22} first-call complete {fc:.0%} | correct among complete "
              f"{'-' if cc is None else f'{cc:.0%}'} | pass {d['pass_rate']:.0%} | calls {d['calls']} | {d['kind']}",
              flush=True)
    res["families"] = per
    res["rows"] = [{"template": t["template"], "seed_index": i, "calls": [
        {k: r[k] for k in ("status", "kind", "has_code", "pass", "output_tokens")} for r in rr]}
        for i, (t, rr) in enumerate(zip(tasks, rows))]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
