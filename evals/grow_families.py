"""
Grow the pool of admitted coding families (stage 11 admission: valid, novel, grounded, corroborated-hard), so that
weight learning can hold out whole families. Starts from an existing families file and never drops families.

    python evals/grow_families.py --start docs/results/transfer/code_families_6.json --target 8 \
        --out docs/results/weight_learning/families.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from code_curriculum import CodeCurriculum   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--start", required=True)
    ap.add_argument("--target", type=int, default=8, help="new families to admit")
    ap.add_argument("--attempts", type=int, default=8, help="proposals per session (fresh conversation)")
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from model_port import AdaptionModel, BudgetedModel
    model = BudgetedModel(AdaptionModel(), max_calls=a.max_calls)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if not os.path.exists(a.out):
        shutil.copy(a.start, a.out)
    cur = CodeCurriculum(model=model, path=a.out, workers=a.workers).load()
    start_n, events = len(cur.families), []
    for s in range(a.sessions):
        need = a.target - (len(cur.families) - start_n)
        if need <= 0:
            break
        try:
            new = cur.propose(target=need, max_attempts=a.attempts)
        except Exception as e:          # budget exhausted or API error: keep what was admitted (already saved)
            events.append({"session": s, "error": type(e).__name__})
            break
        print(f"session {s}: admitted {[f.name for f in new]}", flush=True)
    events += cur.events
    json.dump({"start": start_n, "end": len(cur.families), "families": [f.name for f in cur.families],
               "model_calls": model.calls, "events": events},
              open(os.path.splitext(a.out)[0] + "_log.json", "w"), indent=2)
    print(f"families: {start_n} -> {len(cur.families)}; model calls {model.calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
