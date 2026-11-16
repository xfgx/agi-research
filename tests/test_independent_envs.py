from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from candidate_schema import CandidateError
from independent_envs import CharacterTextEnvironment, TokenTextEnvironment

CANDIDATE = {"name": "transfer_text", "input_type": "text", "target": ["uppercase_text", "reverse_text"]}

def test_same_schema_transfers_but_semantics_are_independent():
    a, b = CharacterTextEnvironment(), TokenTextEnvironment()
    ra, rb = a.registry(), b.registry()
    assert ra is not rb
    assert ra["reverse_text"].run is not rb["reverse_text"].run
    out_a = a.evaluate(CANDIDATE, "red blue").value
    out_b = b.evaluate(CANDIDATE, "red blue").value
    assert out_a == "EULB DER"
    assert out_b == "BLUE RED"
    assert out_a != out_b

def test_candidate_cannot_transfer_an_operation_missing_in_second_environment():
    a, b = CharacterTextEnvironment(), TokenTextEnvironment()
    candidate = {"name": "bad_transfer", "input_type": "text", "target": ["reverse_text", "missing_text"]}
    a.evaluate(candidate, "red") if False else None
    try:
        b.evaluate(candidate, "red")
    except CandidateError:
        pass
    else:
        raise AssertionError("missing operation accepted")
