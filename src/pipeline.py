"""
One bounded cycle of the multi-layer evolution system.

  0. CONSTITUTION  verify the sealed core; refuse to run if it changed.
  1. BLIND SPOTS   probe the model (answer + confidence) against oracles.
  2. LEARN         gated skill learning for blind-spot families first
                   (oracles: generators, Lean kernel; sandboxed code).
  3. EVOLVE        one generation of forks of the periphery (router policy):
                   merge only with a strict train gain and no loss on confirm.
  4. DISTILL       (opt-in) export oracle-verified traces of learned skills as
                   an SFT dataset for a LoRA adapter (System 2 -> System 1).
  5. REPORT        everything measured, logged, and reversible.

Nothing in a cycle can modify the core; every acceptance is decided by an
external check, never by the model's own judgement.

    python src/pipeline.py --model mock --state state/cycle
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from agent import Agent                                  # noqa: E402
from blindspots import BlindSpotMap                      # noqa: E402
from constitution import require_intact                  # noqa: E402
from evolution import Evolution                          # noqa: E402
from learner import Learner, LearnerConfig               # noqa: E402
from model_port import AdaptionModel, BudgetedModel, MockLearnerModel  # noqa: E402
from program_skills import ProgramSkillLibrary           # noqa: E402
from router import data_tokens                           # noqa: E402
from task_families import FAMILIES, sample               # noqa: E402

PARA = ("Rewrite the following task in different, natural wording, as a real user might ask it. "
        "Keep every number and every quoted string exactly as is (keep the quotes), and keep the "
        "requested answer format. Reply with only the rewritten task.")


def paraphrase_set(model, lib, seed, n, workers=1):
    from concurrent.futures import ThreadPoolExecutor
    items = [(t, g) for s in lib.skills for t, g in sample(s.family, n, seed, hard=True)]
    with ThreadPoolExecutor(max(workers, 1)) as ex:
        paras = list(ex.map(lambda x: (model.generate(PARA, [{"role": "user", "content": x[0]}]) or "").strip(), items))
    return [(p, g) for (t, g), p in zip(items, paras) if p and p != t and data_tokens(p) == data_tokens(t)]


def export_distill(lib, path, per_family=200, seed=7000):
    """Oracle-verified (task, answer) pairs from accepted skills, for SFT."""
    rows = 0
    with open(path, "w", encoding="utf-8") as fh:
        for s in lib.skills:
            tasks = sample(s.family, per_family, seed) + sample(s.family, per_family // 4, seed, hard=True)
            answers = lib.solve_batch([t for t, _ in tasks])
            for (t, g), (a, _) in zip(tasks, answers):
                if a is not None and a.strip() == g:      # keep only oracle-confirmed traces
                    fh.write(json.dumps({"instruction": t, "response": a}, ensure_ascii=False) + "\n")
                    rows += 1
    return rows


def cycle(model, families, state, n_probe=8, forks=3, distill=False, workers=1, min_score=0.2,
          distill_seed=7000):
    require_intact()
    os.makedirs(state, exist_ok=True)
    rep = {"started": time.time()}
    bs = BlindSpotMap(model=model, workers=workers)
    rep["blind_spots"] = bs.probe(families, n=n_probe)
    targets = bs.priorities(min_score)
    rep["targets"] = targets

    lib = ProgramSkillLibrary.load(os.path.join(state, "skills.json"))
    if targets:
        learner = Learner(agent=Agent(model=model, workers=workers), library=lib, families=targets,
                          cfg=LearnerConfig(n_val=20, epochs=1),
                          log_path=os.path.join(state, "learning_log.jsonl"))
        learner.run()
        rep["learned"] = [e["family"] for e in learner.events if e["event"] == "accept"]

    if lib.skills and forks:
        evo = Evolution(model=model, library=lib, path=os.path.join(state, "genome.json")).load()
        train, confirm = paraphrase_set(model, lib, 4000, 3, workers), paraphrase_set(model, lib, 4100, 3, workers)
        if train and confirm:
            rec = evo.generation(train, confirm, k=forks)
            rep["evolution"] = {"merged": rec["merged"], "parent": rec["parent_train"],
                                "forks": [f["score"] for f in rec["forks_train"]]}

    if distill and lib.skills:
        # a new seed per cycle gives new verified traces; autodistill de-duplicates
        path = os.path.join(state, f"distill_train_s{distill_seed}.jsonl")
        rep["distill_rows"] = export_distill(lib, path, seed=distill_seed)
        rep["distill_dataset"] = path   # launch with: python evals/distill.py launch --data <path>
    rep["library_version"] = lib.version
    rep["model_calls"] = getattr(model, "calls", None)
    json.dump(rep, open(os.path.join(state, "cycle_report.json"), "w"), indent=2, ensure_ascii=False)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--state", default="state/cycle")
    ap.add_argument("--families", default=None)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--forks", type=int, default=3)
    ap.add_argument("--distill", action="store_true")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--families-file", default=None, help="families.json of model-proposed families")
    ap.add_argument("--min-score", type=float, default=0.2)
    ap.add_argument("--distill-seed", type=int, default=7000)
    a = ap.parse_args()
    inner = MockLearnerModel() if a.model == "mock" else AdaptionModel()
    extra = []
    if a.families_file:
        from task_families import register_family
        for f in json.load(open(a.families_file, encoding="utf-8")):
            register_family(f["name"], f["code"])
            extra.append(f["name"])
    fams = a.families.split(",") if a.families else (
        ["arithmetic", "reverse_string", "sort_numbers", "digit_sum"] if a.model == "mock" else list(FAMILIES) + extra)
    rep = cycle(BudgetedModel(inner, max_calls=a.max_calls), fams, a.state, a.n_probe, a.forks,
                a.distill, a.workers, a.min_score, a.distill_seed)
    print(json.dumps({k: v for k, v in rep.items() if k != "blind_spots"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
