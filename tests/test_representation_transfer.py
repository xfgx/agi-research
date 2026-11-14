from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from representation_envs import DelimitedSequenceEnvironment, ListSequenceEnvironment

CANDIDATE = {"name": "long_sequence_pipeline", "input_type": "sequence", "target": ["sort_sequence", "reverse_sequence", "rotate_sequence"]}

def test_three_step_candidate_transfers_across_representations():
    a = ListSequenceEnvironment(); b = DelimitedSequenceEnvironment()
    result_a = a.evaluate(CANDIDATE, [3, 1, 2, 4])
    result_b = b.evaluate(CANDIDATE, "3|1|2|4")
    assert result_a.value == [3, 2, 1, 4]
    assert result_b.value == "3|2|1|4"
    assert result_a.candidate.target == result_b.candidate.target

def test_operation_implementations_are_not_shared():
    a = ListSequenceEnvironment().registry(); b = DelimitedSequenceEnvironment().registry()
    assert all(a[name].run is not b[name].run for name in CANDIDATE["target"])
