"""
Stage 6 evaluation: do skills compound? Learning composite families with vs
without access to the verified skill library.

For each composite family (built from two existing ones) and each condition:
  scratch  the model writes the skill from scratch (no library listed)
  compose  the prompt lists the verified library skills; new code may reuse
           them via call(family, task_text)
we run several independent learning trials (different training examples) and
record acceptance, attempts, skill-writing calls, code size, whether the
library was reused, and the accepted skill's accuracy on an unseen harder test
split. The composite family's own ground truth comes from local generators.

    python evals/composition.py                       # offline mock
    python evals/composition.py --model adaption --trials 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                                         # noqa: E402
from learner import Learner, LearnerConfig, accuracy            # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel, _BIN, _REV  # noqa: E402
from program_skills import ProgramSkill, ProgramSkillLibrary    # noqa: E402
from task_families import register_family, sample               # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results")


def load_library(mode):
    if mode == "mock":
        return [ProgramSkill("to_binary@v1", "to_binary", _BIN, 1.0),
                ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0)]
    for f in json.load(open(os.path.join(RES, "cur2", "families.json"), encoding="utf-8")):
        register_family(f["name"], f["code"])
    skills = [ProgramSkill(**s) for s in json.load(open(os.path.join(RES, "cur2", "skills.json"),
                                                       encoding="utf-8"))["skills"]]
    skills += [ProgramSkill(**s) for s in json.load(open(os.path.join(RES, "live4", "skills.json"),
                                                        encoding="utf-8"))["skills"]
               if s["family"] == "run_length"]
    return skills


def trial(model, base_skills, comp, compose, epoch, n_val):
    lib = ProgramSkillLibrary(skills=list(base_skills))
    fams = [s.family for s in base_skills] + [comp]
    learner = Learner(agent=Agent(model=model), library=lib, families=fams,
                      cfg=LearnerConfig(n_val=n_val, compose=compose, max_attempts=3))
    learner.agent.program_skills = lib
    base = {f: learner._agent_acc(lib, f) for f in fams if f != comp}
    base[comp] = 0.0  # composite baseline not needed for this comparison (gate still needs >= 0.95)
    c0 = model.calls
    new = learner.improve_family(comp, base, epoch)
    acc = [e for e in learner.events if e["event"] == "accept"]
    row = {"family": comp, "compose": compose, "epoch": epoch, "accepted": new is not None,
           "attempts": acc[0]["attempt"] if acc else None, "calls": model.calls - c0,
           "rejects": [e["reason"] for e in learner.events if e["event"] == "reject"]}
    if new is not None:
        sk = next(s for s in lib.skills if s.family == comp)
        test = sample(comp, 30, 2000, hard=True)
        ans = [a for a, _ in lib.solve_batch([t for t, _ in test])]
        row.update(lines=len([l for l in sk.code.splitlines() if l.strip()]),
                   uses_library=bool(re.search(r"\bcall\(", sk.code)),
                   ood_acc=accuracy(ans, [a for _, a in test]), code=sk.code)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--families", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = BudgetedModel(MockLearnerModel() if args.model == "mock" else AdaptionModel())
    base_skills = load_library(args.model)
    comps = (args.families.split(",") if args.families else
             ["reverse_binary"] if args.model == "mock" else
             ["lcs_of_binaries", "palindromes_in_binary", "rle_inversions"])
    rows = []
    for comp in comps:
        for compose in (False, True):
            for ep in range(args.trials):
                r = trial(model, base_skills, comp, compose, ep, args.n_val)
                rows.append(r)
                print(f"{comp:<24}{'compose' if compose else 'scratch':<9}trial {ep}: "
                      f"accepted={r['accepted']} attempts={r['attempts']} calls={r['calls']} "
                      f"lines={r.get('lines')} uses_library={r.get('uses_library')} "
                      f"ood={r.get('ood_acc')}", flush=True)
    print("\nsummary:")
    for compose in (False, True):
        rs = [r for r in rows if r["compose"] == compose]
        ok = [r for r in rs if r["accepted"]]
        mean = lambda k: sum(r[k] for r in ok) / len(ok) if ok else float("nan")
        print(f"  {'compose' if compose else 'scratch':<8} accepted {len(ok)}/{len(rs)}  "
              f"first-try {sum(r['attempts'] == 1 for r in ok)}/{len(rs)}  "
              f"mean calls {sum(r['calls'] for r in rs) / len(rs):.2f}  mean lines {mean('lines'):.1f}  "
              f"reuse {sum(bool(r.get('uses_library')) for r in ok)}/{len(ok)}  mean OOD {mean('ood_acc'):.0%}")
    if args.out:
        json.dump(rows, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
