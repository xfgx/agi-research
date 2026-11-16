"""Stage 22: reject, adapt, and verify in a held-out environment."""
from __future__ import annotations
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from continual_learning import ContinualLearner, HeldOutSequenceEnvironment, OPS, candidate_for

TRANSFERRED = candidate_for(("sort_sequence", "reverse_sequence", "rotate_sequence"))

def run() -> dict[str, object]:
    environment = HeldOutSequenceEnvironment()
    holdouts = ("9|1|4|2", "8|3|7|0", "5|2|6|1")
    prior_only = ContinualLearner(environment, [TRANSFERRED])
    pre = [prior_only.predict(value) for value in holdouts]
    candidates = [candidate_for(tuple(ops)) for ops in itertools.permutations(OPS)]
    learner = ContinualLearner(environment, candidates)
    demos = ("3|1|4|2", "8|0|5|2")
    for value in demos:
        learner.observe(value, environment.answer(value))
    post = [learner.predict(value) for value in holdouts]
    return {
        "environment": environment.name,
        "initial_candidates": learner.initial_count,
        "observations": learner.observations,
        "survivors": len(learner.candidates),
        "transferred_prior_false_accepts": sum(p.value is not None and p.value != environment.answer(v) for p, v in zip(pre, holdouts)),
        "post_correct": sum(p.value == environment.answer(v) for p, v in zip(post, holdouts)),
        "post_false_accepts": sum(p.value is not None and p.value != environment.answer(v) for p, v in zip(post, holdouts)),
        "post_abstentions": sum(p.value is None for p in post),
        "registry_unchanged": learner.registry_fingerprint == tuple(sorted(environment.registry())),
        "learned_target": learner.candidates[0]["target"] if len(learner.candidates) == 1 else None,
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
