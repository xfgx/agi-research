"""
Ablation: is the base model's OOD failure just a reasoning-budget limit?

Runs the model alone (no skills) on harder OOD tasks with a given
max_output_tokens, reporting lenient accuracy and how many replies were cut off.

    python evals/budget_ablation.py --families-file state/cur2/families.json \
        --families longest_common_subsequence,count_inversions --n 10 --max-output-tokens 65536
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                          # noqa: E402
from learner import accuracy, lenient            # noqa: E402
from model_port import AdaptionModel             # noqa: E402
from program_skills import ProgramSkillLibrary   # noqa: E402
from task_families import register_family, sample  # noqa: E402

OOD_SEED = 2000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", required=True)
    ap.add_argument("--families-file", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-output-tokens", type=int, default=65536)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.families_file:
        for f in json.load(open(args.families_file, encoding="utf-8")):
            register_family(f["name"], f["code"])
    model = AdaptionModel(max_output_tokens=args.max_output_tokens, timeout=1800)
    agent = Agent(model=model, workers=args.workers, max_steps=2)
    rows = {}
    for fam in args.families.split(","):
        tasks = sample(fam, args.n, OOD_SEED, hard=True)   # same first-n OOD tasks as the main eval
        before = model.incomplete
        ans = agent.run_batch([t for t, _ in tasks], program_skills=ProgramSkillLibrary())
        gold = [a for _, a in tasks]
        rows[fam] = {"strict": accuracy(ans, gold), "lenient": lenient(ans, gold),
                     "cut_off": model.incomplete - before, "n": len(tasks), "answers": ans}
        print(f"{fam:<30} lenient {rows[fam]['lenient']:.0%}  strict {rows[fam]['strict']:.0%}  "
              f"cut off {rows[fam]['cut_off']}/{len(tasks)}  (max_output_tokens={args.max_output_tokens})",
              flush=True)
    print(f"failed calls: {model.failures}")
    if args.out:
        json.dump(rows, open(args.out, "w", encoding="utf-8"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
