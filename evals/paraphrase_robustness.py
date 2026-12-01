"""
Stage 5 evaluation: do learned skills survive paraphrased requests?

  1. PARAPHRASE  the base model rewrites held-out OOD test tasks in natural wording.
                 A paraphrase is kept only if it preserves the task data exactly
                 (same quoted strings / integers), so the gold answer is unchanged.
  2. SCORE       on the paraphrases:
                   base         model only
                   skills       literal skill matching, model fallback
                   skills+route Router rewrites into a skill's format (data-checked),
                                skill answers, model fallback otherwise

    python evals/paraphrase_robustness.py                     # offline mock
    python evals/paraphrase_robustness.py --model adaption --workers 10 --n 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                                        # noqa: E402
from learner import accuracy, lenient                          # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel, _REV, _SORT  # noqa: E402
from program_skills import ProgramSkill, ProgramSkillLibrary   # noqa: E402
from router import Router, data_tokens                         # noqa: E402
from task_families import register_family, sample              # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2")
PARA = ("Rewrite the following task in different, natural wording, as a real user might ask it. "
        "Keep every number and every quoted string exactly as is (keep the quotes), and keep the "
        "requested answer format. Reply with only the rewritten task.")


def paraphrase_all(model, tasks, workers):
    from concurrent.futures import ThreadPoolExecutor
    one = lambda t: (model.generate(PARA, [{"role": "user", "content": t}]) or "").strip()
    with ThreadPoolExecutor(max(workers, 1)) as ex:
        return list(ex.map(one, tasks))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2000, help="OOD test seed (3000 = fresh confirmation set)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reuse", default=None, help="earlier --out file: reuse its paraphrases and base answers")
    args = ap.parse_args()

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

    prev = json.load(open(args.reuse, encoding="utf-8")) if args.reuse else None
    if prev:  # reuse paraphrases + base answers from an earlier run (same tasks, no re-paying)
        kept = [tuple(k) for k in prev["kept"]]
        items = [None] * prev["n_generated"]
    else:
        items = []  # (family, original, paraphrase, gold)
        for f in fams:
            tasks = sample(f, args.n, args.seed, hard=True)
            paras = paraphrase_all(model, [t for t, _ in tasks], args.workers)
            items += [(f, t, p, g) for (t, g), p in zip(tasks, paras)]
        kept = [it for it in items if it[2] and it[2] != it[1] and data_tokens(it[2]) == data_tokens(it[1])]
    literal = [a for a, _ in lib.solve_batch([p for _, _, p, _ in kept])]
    print(f"paraphrases: {len(items)} generated, {len(kept)} kept (data preserved), "
          f"literal skill still fires on {sum(a is not None for a in literal)}/{len(kept)}", flush=True)
    paras, gold = [p for _, _, p, _ in kept], [g for *_, g in kept]

    cache: dict = dict(zip([k[2] for k in kept], prev["answers"]["base"])) if prev else {}
    base = Agent(model=model, workers=args.workers).run_batch(paras, program_skills=ProgramSkillLibrary(), cache=cache)
    calls0 = model.calls
    skills = Agent(model=model, workers=args.workers).run_batch(paras, program_skills=lib, cache=cache)
    router = Router(model=model, library=lib)
    routed = Agent(model=model, workers=args.workers, router=router).run_batch(paras, program_skills=lib, cache=cache)
    reasons = {}
    for e in router.events:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1

    rows = {"base": base, "skills": skills, "skills+route": routed}
    print(f"\n{'arm':<14}{'strict':>8}{'lenient':>9}")
    for k, v in rows.items():
        print(f"{k:<14}{accuracy(v, gold):>8.0%}{lenient(v, gold):>9.0%}")
    print("\nper family (lenient): base / skills / skills+route")
    for f in fams:
        idx = [i for i, it in enumerate(kept) if it[0] == f]
        g = [gold[i] for i in idx]
        print(f"  {f:<30}" + " / ".join(f"{lenient([v[i] for i in idx], g):.0%}" for v in rows.values())
              + f"   (n={len(idx)})")
    print(f"\nrouter outcomes: {reasons}; model calls after base arm: {model.calls - calls0}")
    if args.out:
        json.dump({"kept": kept, "answers": rows, "router_events": router.events,
                   "n_generated": len(items)}, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    ok = lenient(routed, gold) >= lenient(skills, gold) and lenient(routed, gold) >= lenient(base, gold)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
