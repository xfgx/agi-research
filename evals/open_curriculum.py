"""
Stage 4a evaluation: open-ended curriculum.

  1. PROPOSE  the agent invents new task families (generator programs), which
              are admitted only if valid, diverse, novel and grounded
              (see src/curriculum.py).
  2. LEARN    the Stage 3b loop then learns skills for admitted families,
              with a few built-in families kept for the no-forgetting check.
  3. SCORE    before/after on test + harder OOD splits of every family.

Caveat (reported, not hidden): gold answers of model-proposed families come
from model-written generators; the grounding check (independent direct
answers must agree >= 60%) is what makes them trustworthy, not a human label.

    python evals/open_curriculum.py                         # offline mock
    python evals/open_curriculum.py --model adaption --state state/cur1 --workers 12
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from agent import Agent                                                # noqa: E402
from curriculum import Curriculum                                      # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel  # noqa: E402
from self_learning import experiment                                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--state", default=None)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--target", type=int, default=3, help="new families to admit")
    ap.add_argument("--attempts", type=int, default=6, help="max proposals")
    ap.add_argument("--base-families", default="arithmetic,to_binary")
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    inner = MockLearnerModel() if args.model == "mock" else AdaptionModel()
    name = getattr(inner, "model", type(inner).__name__)
    model = BudgetedModel(inner, max_calls=args.max_calls)
    state = args.state or tempfile.mkdtemp(prefix="agi-cur-")
    os.makedirs(state, exist_ok=True)

    cur = Curriculum(agent=Agent(model=model, workers=args.workers),
                     path=os.path.join(state, "families.json"), model_name=name).load()
    new = cur.propose(target=args.target, max_attempts=args.attempts)
    print("curriculum events:")
    for ev in cur.events:
        detail = ev.get("reason") or f"checks {ev['checks']}"
        print(f"  {ev['event']:<15}{str(ev['name']):<24}attempt {ev['attempt']}: {detail}")
    for f in new:
        print(f"\n--- admitted family {f.name}: {f.description}\n{f.code}")
    if not new:
        print("no family admitted -> FAIL")
        return 1

    fams = [f for f in args.base_families.split(",") if f] + [f.name for f in cur.families]
    ok, _ = experiment(model, name, fams, state, args.n_val, args.n_test, args.workers,
                       label="open_curriculum")
    print(f"\nmodel calls total: {model.calls}")
    if args.state is None:
        shutil.rmtree(state, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
