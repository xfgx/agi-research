"""
Stage 7 evaluation: blind-spot mapping drives the curriculum.

  1. PROBE    the model answers every (family, easy/hard) cell with a stated
              confidence; the oracle grades it -> blind-spot map.
  2. TARGET   families with blind spots (confident + wrong) are learned first,
              through the usual gated Learner.
  3. RE-MAP   on fresh held-out tasks, the SYSTEM (skills first, model otherwise;
              a skill's confidence is its validation accuracy) is probed again.

    python evals/blindspots_eval.py                        # offline mock
    python evals/blindspots_eval.py --model adaption --n 8 --workers 16 --state state/bs
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                                    # noqa: E402
from blindspots import BlindSpotMap, PROBE, parse          # noqa: E402
from constitution import require_intact                    # noqa: E402
from learner import Learner, LearnerConfig, lenient        # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel  # noqa: E402
from program_skills import ProgramSkillLibrary             # noqa: E402
from task_families import FAMILIES, register_family, sample  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2", "families.json")


def system_map(model, lib, families, n, workers):
    """Probe the whole system on fresh test tasks (seed 1000 easy / 2000 hard)."""
    from concurrent.futures import ThreadPoolExecutor
    conf_of = {s.family: round(100 * s.val_acc) for s in lib.skills}
    jobs = [(f, hard, t, g) for f in families for hard in (False, True)
            for t, g in sample(f, n, 2000 if hard else 1000, hard=hard)]
    picks = lib.solve_batch([j[2] for j in jobs])

    def one(args):
        (f, hard, t, g), (ans, skill) = args
        if ans is not None:
            return ans, conf_of[skill.split("@")[0]]
        return parse(model.generate(PROBE, [{"role": "user", "content": t}]))
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(one, zip(jobs, picks)))
    bs = BlindSpotMap(model=None)
    for (f, hard, t, g), (ans, conf) in zip(jobs, outs):
        bs.cells.setdefault((f, "hard" if hard else "easy"), []).append(
            {"ok": lenient([ans], [g]) == 1.0, "conf": conf or 0, "parsed": conf is not None})
    return bs.report()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--state", default=None)
    ap.add_argument("--min-score", type=float, default=0.2)
    args = ap.parse_args()
    require_intact()

    if args.model == "mock":
        inner, fams = MockLearnerModel(), ["arithmetic", "reverse_string", "sort_numbers", "digit_sum"]
    else:
        inner = AdaptionModel()
        fams = list(FAMILIES)
        for f in json.load(open(RES, encoding="utf-8")):
            register_family(f["name"], f["code"])
            fams.append(f["name"])
    model = BudgetedModel(inner)

    bs = BlindSpotMap(model=model, workers=args.workers)
    before = bs.probe(fams, n=args.n)
    targets = bs.priorities(args.min_score)
    print(f"{'cell':<40}{'acc':>6}{'conf':>7}{'blind':>7}")
    for k, r in before.items():
        print(f"{k:<40}{r['accuracy']:>6.0%}{r['mean_conf']:>7.0f}{r['blind_spot_score']:>7.0%}")
    print(f"\nlearning targets (blind spots first): {targets}  [probe calls: {model.calls}]", flush=True)

    lib_path = os.path.join(args.state, "skills.json") if args.state else None
    lib = ProgramSkillLibrary.load(lib_path) if lib_path else ProgramSkillLibrary()
    if targets:
        learner = Learner(agent=Agent(model=model, workers=args.workers), library=lib, families=targets,
                          cfg=LearnerConfig(n_val=20, epochs=1),
                          log_path=os.path.join(args.state, "learning_log.jsonl") if args.state else None)
        learner.run()
        print("accepted:", [e["family"] for e in learner.events if e["event"] == "accept"], flush=True)

    after = system_map(model, lib, fams, args.n, args.workers)
    agg = lambda rep, k: sum(r[k] for r in rep.values()) / len(rep)
    print(f"\n{'cell':<40}{'blind before':>13}{'blind after':>12}{'acc before':>11}{'acc after':>10}")
    for k in before:
        print(f"{k:<40}{before[k]['blind_spot_score']:>13.0%}{after[k]['blind_spot_score']:>12.0%}"
              f"{before[k]['accuracy']:>11.0%}{after[k]['accuracy']:>10.0%}")
    print(f"{'MEAN':<40}{agg(before, 'blind_spot_score'):>13.0%}{agg(after, 'blind_spot_score'):>12.0%}"
          f"{agg(before, 'accuracy'):>11.0%}{agg(after, 'accuracy'):>10.0%}")
    print(f"total model calls: {model.calls}")
    if args.state:
        json.dump({"before": before, "after": after, "targets": targets},
                  open(os.path.join(args.state, "blindspots.json"), "w"), indent=2)
    return 0 if agg(after, "blind_spot_score") <= agg(before, "blind_spot_score") else 1


if __name__ == "__main__":
    raise SystemExit(main())
