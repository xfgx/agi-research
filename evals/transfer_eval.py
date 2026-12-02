"""
Transfer test: does experience help on a task family with NO stored experience of
its own?

Training stream: all families (verified solutions + lessons, tagged by family).
Test: fresh tasks; for each task the memory HIDES everything from that task's own
family, so only experience from other families can be used.

Arms: direct | memory_same (own family, upper reference) | memory_other (other
families' verified solutions) | lessons_other (other families' lessons) |
memory_other+lessons_other

    python evals/transfer_eval.py --families docs/results/transfer/code_families_6.json \
        --n-train 8 --n-test 12 --workers 12 --out out/transfer.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from code_curriculum import CodeCurriculum     # noqa: E402
from code_learning import Memory, attempt      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", required=True)
    ap.add_argument("--n-train", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="out/transfer.json")
    a = ap.parse_args()
    from model_port import AdaptionModel
    model = AdaptionModel()
    cur = CodeCurriculum(model=model, path=a.families).load()
    train = [f.make_task(300 + i) for f in cur.families for i in range(a.n_train)]
    test = [f.make_task(400 + i) for f in cur.families for i in range(a.n_test)]
    pool = ThreadPoolExecutor(a.workers)
    mem = Memory()
    tr = list(pool.map(lambda t: attempt(model, t, rounds=a.rounds, learn_lessons=mem), train))
    for t, r in zip(train, tr):
        if r["hidden_pass"]:
            mem.add(t["task"], r["code"], t["template"])
    print(f"training: {sum(r['hidden_pass'] for r in tr)}/{len(train)} verified, lessons {len(mem.lessons)}", flush=True)
    sol_only = Memory.__new__(Memory); sol_only.items, sol_only.lessons, sol_only.fam_of = mem.items, [], mem.fam_of
    les_only = Memory.__new__(Memory); les_only.items, les_only.lessons, les_only.fam_of = [], mem.lessons, {}
    res = {}
    for arm, kw in (("direct", {}),
                    ("memory_same", {"memory": sol_only}),
                    ("memory_other", {"memory": sol_only, "transfer": True}),
                    ("lessons_other", {"memory": les_only, "lessons": True, "transfer": True}),
                    ("memory_other+lessons_other", {"memory": mem, "lessons": True, "transfer": True})):
        rows = list(pool.map(lambda t: attempt(model, t, **kw), test))
        per = {}
        for t, r in zip(test, rows):
            d = per.setdefault(t["template"], [0, 0]); d[0] += r["hidden_pass"]; d[1] += 1
        res[arm] = {"pass": sum(r["hidden_pass"] for r in rows) / len(rows), "per_family": per}
        print(f"{arm:<28} {res[arm]['pass']:.0%}  {per}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"results": res, "lessons": mem.lessons, "train_verified": sum(r["hidden_pass"] for r in tr)},
              open(a.out, "w"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
