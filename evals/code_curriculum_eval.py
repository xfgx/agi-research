"""
Stage 11 evaluation: self-generated coding curriculum at the model's own blind spots.

  1. PROPOSE  the model invents coding task families; only valid, novel, grounded,
              corroborated-hard ones are admitted (src/code_curriculum.py)
  2. LEARN    on the admitted families: a training stream (seed 100+) solved with
              repair; hidden-verified solutions and lessons go to memory
  3. TEST     fresh tasks (seed 200+): direct vs memory vs lessons vs repair

    python evals/code_curriculum_eval.py --model adaption --target 3 --attempts 8 \
        --n-train 6 --n-test 8 --workers 12 --out out/cc.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from code_curriculum import CodeCurriculum   # noqa: E402
from code_learning import Memory, attempt, gate_lessons    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument("--attempts", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=6, help="training tasks per admitted family")
    ap.add_argument("--n-test", type=int, default=8, help="test tasks per admitted family")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-val", type=int, default=6, help="validation tasks per family for the lesson gate")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="out/cc.json")
    ap.add_argument("--families", default=None, help="families.json to reuse instead of proposing")
    ap.add_argument("--propose", action="store_true", help="with --families: propose MORE families on top")
    ap.add_argument("--save-to", default=None, help="write the curriculum here instead of overwriting --families")
    a = ap.parse_args()
    from model_port import AdaptionModel
    model = AdaptionModel()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fam_path = a.families or os.path.join(os.path.dirname(os.path.abspath(a.out)), "code_families.json")
    cur = CodeCurriculum(model=model, path=fam_path, workers=a.workers).load()
    if a.save_to:
        cur.path = a.save_to
    if not a.families or a.propose:
        cur.propose(target=a.target, max_attempts=a.attempts)
    for e in cur.events:
        print(e["event"], e.get("fn", ""), e.get("checks") or e.get("reason"), flush=True)
    if not cur.families:
        print("no family admitted")
        json.dump({"events": cur.events}, open(a.out, "w"), indent=2)
        return 1
    for f in cur.families:
        print(f"\n--- {f.fn}: {f.spec}\n", flush=True)

    train = [f.make_task(100 + i) for f in cur.families for i in range(a.n_train)]
    test = [f.make_task(200 + i) for f in cur.families for i in range(a.n_test)]
    pool = ThreadPoolExecutor(a.workers)
    mem = Memory()
    tr = list(pool.map(lambda t: attempt(model, t, rounds=a.rounds, learn_lessons=mem), train))
    for t, r in zip(train, tr):
        if r["hidden_pass"]:
            mem.add(t["task"], r["code"])
    print(f"training stream: {sum(r['hidden_pass'] for r in tr)}/{len(train)} verified; lessons {len(mem.lessons)}")
    for _, l, _f in mem.lessons[:6]:
        print("  lesson:", l.replace("\n", " ")[:220])
    lessons_only = Memory.__new__(Memory)
    lessons_only.items, lessons_only.lessons = [], mem.lessons
    val = {f.name: [f.make_task(150 + i) for i in range(a.n_val)] for f in cur.families}
    gated, gate_report = gate_lessons(model, mem, val, workers=a.workers)
    print("lesson gate:", json.dumps({k: {kk: (vv[:80] if isinstance(vv, str) else vv) for kk, vv in v.items()}
                                      for k, v in gate_report.items()}), flush=True)
    mem_gated = Memory.__new__(Memory)
    mem_gated.items, mem_gated.lessons = mem.items, gated.lessons
    res = {}
    for arm, kw in (("direct", {}), ("memory", {"memory": mem}), ("lessons", {"memory": lessons_only, "lessons": True}),
                    ("memory+lessons", {"memory": mem, "lessons": True}),
                    ("gated_lessons", {"memory": gated, "lessons": True}),
                    ("memory+gated_lessons", {"memory": mem_gated, "lessons": True}),
                    ("repair", {"rounds": a.rounds}),
                    ("memory+repair", {"memory": mem, "rounds": a.rounds})):
        rows = list(pool.map(lambda t: attempt(model, t, **kw), test))
        per = {}
        for t, r in zip(test, rows):
            d = per.setdefault(t["template"], [0, 0]); d[0] += r["hidden_pass"]; d[1] += 1
        res[arm] = {"pass": sum(r["hidden_pass"] for r in rows) / len(rows), "per_family": per}
        print(f"{arm:<15} hidden-test pass {res[arm]['pass']:.0%}  {per}", flush=True)
    json.dump({"events": cur.events, "families": [f.__dict__ for f in cur.families], "results": res,
               "train_verified": sum(r["hidden_pass"] for r in tr), "n_train": len(train),
               "lessons": mem.lessons, "lesson_gate": gate_report}, open(a.out, "w"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
