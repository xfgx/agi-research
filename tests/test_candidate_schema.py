from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from candidate_schema import CandidateError, default_registry, parse_candidate_json, validate_candidate


def valid():
    return {"name": "new_text_family", "input_type": "text", "target": ["uppercase_text", "reverse_text"]}


def test_valid_typed_candidate():
    candidate = validate_candidate(valid(), default_registry())
    assert candidate.output_type == "text"
    assert candidate.target == ("uppercase_text", "reverse_text")


def test_unknown_operation_and_wrong_type_fail_closed():
    for target in [["run_python"], ["reverse_text", "swap_record"]]:
        payload = valid(); payload["target"] = target
        try:
            validate_candidate(payload, default_registry())
        except CandidateError:
            pass
        else:
            raise AssertionError("unsafe candidate accepted")


def test_code_like_fields_and_extra_fields_rejected():
    payload = valid(); payload["code"] = "open('/etc/passwd').read()"
    try:
        validate_candidate(payload, default_registry())
    except CandidateError:
        pass
    else:
        raise AssertionError("code field accepted")
    payload = valid(); payload["description"] = "harmless"
    try:
        validate_candidate(payload, default_registry())
    except CandidateError:
        pass
    else:
        raise AssertionError("extra field accepted")


def test_json_size_and_parse_limits():
    try:
        parse_candidate_json("x" * 9000)
    except CandidateError:
        pass
    else:
        raise AssertionError("oversized candidate accepted")
    parsed = parse_candidate_json(json.dumps(valid()))
    assert parsed["name"] == "new_text_family"
