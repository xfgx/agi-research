"""
Stage 3b evaluation: does the agent actually get better from its own experience?

  1. BEFORE  score the agent (empty skill library) on held-out TEST and
             harder out-of-distribution (OOD) splits of every task family.
  2. LEARN   run the Learner (propose -> verify -> gate -> commit), which only
             ever sees train/validation seeds.
  3. AFTER   reload the library FROM DISK into a fresh agent (persistence) and
             re-score the same TEST / OOD splits.

Pass criteria: mean TEST accuracy improves, no family regresses, every
accepted skill came through the gate, and the library survives a reload.

    python evals/self_learning.py                       # offline, MockLearnerModel
    python evals/self_learning.py --model adaption --max-calls 60 --n-val 20 --n-test 20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                                    # noqa: E402
from learner import Learner, LearnerConfig, accuracy       # noqa: E402
from model_port import BudgetedModel, BudgetExceeded, MockLearnerModel, AdaptionModel  # noqa: E402
from program_skills import ProgramSkillLibrary             # noqa: E402
from task_families import FAMILIES, sample                 # noqa: E402

TEST_SEED, OOD_SEED = 1000, 2000  # never used by the Learner


def lenient(answers, gold) -> float:
    """Generous to the baseline: correct if the gold answer appears as a whole
    token anywhere in the reply (ignores quotes, markdown, extra prose). Used to
    separate real capability gains from mere output-format compliance."""
    def hit(a, g):
        return a is not None and re.search(r"(?<![\w,])" + re.escape(g) + r"(?![\w,])", a) is not None
    return sum(hit(a, g) for a, g in zip(answers, gold)) / max(len(gold), 1)


def score(agent, lib, families, n, cache):
    out = {}
    for f in families:
        print(f"  scoring {f} ...", flush=True)
        out[f] = {}
        for split, tasks in (("test", sample(f, n, TEST_SEED)), ("ood", sample(f, n, OOD_SEED, hard=True))):
            ans = agent.run_batch([t for t, _ in tasks], program_skills=lib, cache=cache)
            gold = [a for _, a in tasks]
            out[f][split] = accuracy(ans, gold)
            out[f][split + "_lenient"] = lenient(ans, gold)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--state", default=None, help="dir for skills.json + log (default: temp dir)")
    ap.add_argument("--max-calls", type=int, default=None, help="hard model-call budget")
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--workers", type=int, default=1, help="parallel model calls")
    args = ap.parse_args()

    families = args.families.split(",")
    inner = MockLearnerModel() if args.model == "mock" else AdaptionModel()
    model = BudgetedModel(inner, max_calls=args.max_calls)
    state = args.state or tempfile.mkdtemp(prefix="agi-state-")
    os.makedirs(state, exist_ok=True)
    lib_path = os.path.join(state, "skills.json")

    agent = Agent(model=model, workers=args.workers)
    cache: dict = {}  # model-only answers on test/OOD, reused for skill-less tasks after learning
    before = score(agent, ProgramSkillLibrary(), families, args.n_test, cache)
    calls_before = model.calls
    print(f"[before] scored; model calls so far: {model.calls}", flush=True)

    lib = ProgramSkillLibrary.load(lib_path)
    learner = Learner(agent=agent, library=lib, families=families,
                      model_name=getattr(inner, "model", type(inner).__name__),
                      cfg=LearnerConfig(n_val=args.n_val),
                      log_path=os.path.join(state, "learning_log.jsonl"))
    status = "completed"
    try:
        learner.run()
    except BudgetExceeded as e:
        status = f"stopped: {e}"
    learn_calls = model.calls - calls_before

    fresh_lib = ProgramSkillLibrary.load(lib_path)          # persistence check
    after = score(Agent(model=model, workers=args.workers), fresh_lib, families, args.n_test, cache)

    print(f"{'family':<16}{'test before':>12}{'test after':>12}{'ood before':>12}{'ood after':>11}")
    for f in families:
        b, a = before[f], after[f]
        print(f"{f:<16}{b['test']:>12.0%}{a['test']:>12.0%}{b['ood']:>12.0%}{a['ood']:>11.0%}")
    mean = lambda d, k: sum(v[k] for v in d.values()) / len(d)
    print(f"{'MEAN':<16}{mean(before,'test'):>12.0%}{mean(after,'test'):>12.0%}"
          f"{mean(before,'ood'):>12.0%}{mean(after,'ood'):>11.0%}")
    print("\nlenient grading (gold anywhere in reply; separates format from capability):")
    for f in families:
        b, a = before[f], after[f]
        print(f"{f:<16}{b['test_lenient']:>12.0%}{a['test_lenient']:>12.0%}"
              f"{b['ood_lenient']:>12.0%}{a['ood_lenient']:>11.0%}")
    print(f"{'MEAN':<16}{mean(before,'test_lenient'):>12.0%}{mean(after,'test_lenient'):>12.0%}"
          f"{mean(before,'ood_lenient'):>12.0%}{mean(after,'ood_lenient'):>11.0%}")

    print("\nlearning events:")
    for ev in learner.events:
        if ev["event"] in ("accept", "reject"):
            extra = ev.get("reason") or f"val {ev['val_before']:.0%}->{ev['val_after']:.0%}"
            print(f"  {ev['event']:<7}{ev['family']:<16}attempt {ev['attempt']}: {extra}")
    print(f"\nlearner: {status}; model calls during learning: {learn_calls}; "
          f"library v{fresh_lib.version} with {len(fresh_lib.skills)} skills at {lib_path}")

    report = {"model": args.model, "status": status, "before": before, "after": after,
              "learn_calls": learn_calls, "skills": [s.name for s in fresh_lib.skills],
              "model_answers": cache,
              "events": learner.events}
    with open(os.path.join(state, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    no_regress = all(after[f]["test"] >= before[f]["test"] and after[f]["ood"] >= before[f]["ood"]
                     for f in families)
    improved = mean(after, "test") > mean(before, "test")
    persisted = len(fresh_lib.skills) == len(lib.skills)
    ok = no_regress and improved and persisted
    print(f"no regression: {no_regress}; improved: {improved}; persisted: {persisted} -> "
          f"{'PASS' if ok else 'FAIL'}")
    if args.state is None:
        shutil.rmtree(state, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
