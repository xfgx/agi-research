from __future__ import annotations
import itertools
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from continual_learning import ContinualLearner, HeldOutSequenceEnvironment, OPS, candidate_for

def test_wrong_transferred_pipeline_is_not_trusted():
    env = HeldOutSequenceEnvironment()
    learner = ContinualLearner(env, [candidate_for(("sort_sequence", "reverse_sequence", "rotate_sequence"))])
    assert learner.predict("9|1|4|2").value != env.answer("9|1|4|2")

def test_continual_evidence_selects_heldout_pipeline_without_code_mutation():
    env = HeldOutSequenceEnvironment()
    candidates = [candidate_for(tuple(ops)) for ops in itertools.permutations(OPS)]
    learner = ContinualLearner(env, candidates)
    fingerprint = learner.registry_fingerprint
    for value in ("3|1|4|2", "8|0|5|2"):
        learner.observe(value, env.answer(value))
    assert len(learner.candidates) == 1
    assert learner.candidates[0]["target"] == list(env.target)
    assert learner.registry_fingerprint == fingerprint
    for value in ("9|1|4|2", "8|3|7|0", "5|2|6|1"):
        prediction = learner.predict(value)
        assert prediction.value == env.answer(value)
