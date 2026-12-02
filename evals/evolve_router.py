"""
Stage 7 evaluation: evolve the Router's instructions through forks.

Adversarial paraphrases (data-preserving) of large OOD tasks are split into
TRAIN (selection), CONFIRM (merge check) and TEST (final, never used by
evolution). We report the original vs. the evolved router on TEST.

    python evals/evolve_router.py                                # offline mock (mechanics)
    python evals/evolve_router.py --model adaption --generations 2 --forks 4 --state state/evo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from constitution import require_intact                      # noqa: E402
from evolution import Evolution, fitness                     # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel, _REV, _SORT  # noqa: E402
from program_skills import ProgramSkill, ProgramSkillLibrary  # noqa: E402
from router import ROUTER, Router, data_tokens                # noqa: E402
from task_families import register_family, sample            # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2")
ADV = ("Rewrite the following task in different, natural wording, as a real user might ask it. "
       "Make it a casual, slightly messy message: give the data first and the question after, use "
       "different words for the operation, and you may add a short irrelevant remark that contains "
       "no numbers and no quotes. Keep every number and every quoted string exactly as is (keep the "
       "quotes) and keep the requested answer format. Reply with only the rewritten task.")


def make_set(model, fams, seed, n, workers):
    tasks = [(f, t, g) for f in fams for t, g in sample(f, n, seed, hard=True)]
    with ThreadPoolExecutor(workers) as ex:
        paras = list(ex.map(lambda x: (model.generate(ADV, [{"role": "user", "content": x[1]}]) or "").strip(), tasks))
    return [(p, g) for (f, t, g), p in zip(tasks, paras)
            if p and p != t and data_tokens(p) == data_tokens(t)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--forks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--state", default=None)
    args = ap.parse_args()
    require_intact()

    if args.model == "mock":
        inner = MockLearnerModel()
        lib = ProgramSkillLibrary(skills=[ProgramSkill("reverse_string@v1", "reverse_string", _REV, 1.0),
                                          ProgramSkill("sort_numbers@v1", "sort_numbers", _SORT, 1.0)])
    else:
        inner = AdaptionModel()
        for f in json.load(open(os.path.join(RES, "families.json"), encoding="utf-8")):
            register_family(f["name"], f["code"])
        lib = ProgramSkillLibrary(skills=[ProgramSkill(**s) for s in json.load(
            open(os.path.join(RES, "skills.json"), encoding="utf-8"))["skills"]])
    model = BudgetedModel(inner)
    fams = sorted({s.family for s in lib.skills})
    sets = {name: make_set(model, fams, seed, args.n, args.workers)
            for name, seed in (("train", 4000), ("confirm", 4100), ("test", 4200))}
    print({k: len(v) for k, v in sets.items()}, "adversarial paraphrases kept", flush=True)

    evo = Evolution(model=model, library=lib,
                    path=os.path.join(args.state, "genome.json") if args.state else None).load()
    for g in range(args.generations):
        rec = evo.generation(sets["train"], sets["confirm"], k=args.forks)
        print(f"gen {g}: parent train {rec['parent_train']}  forks {[f['score'] for f in rec['forks_train']]}  "
              f"merged={rec['merged']}", flush=True)
        if "best_confirm" in rec:
            print(f"        confirm parent {rec['parent_confirm']}  best {rec['best_confirm']}", flush=True)

    orig = fitness(Router(model=model, library=lib, instructions=ROUTER), sets["test"])
    evolved = fitness(evo.router(evo.genome), sets["test"])
    print(f"\nTEST (never used by evolution): original {orig}\n                                evolved  {evolved}")
    print(f"model calls: {model.calls}")
    if args.state:
        json.dump({"sets": sets, "test_original": orig, "test_evolved": evolved, "history": evo.history},
                  open(os.path.join(args.state, "evolution.json"), "w"), indent=2, ensure_ascii=False)
    return 0 if evolved["wrong"] <= orig["wrong"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
