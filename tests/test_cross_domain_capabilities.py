from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cross_domain_capabilities import (  # noqa: E402
    CrossDomainRuntime,
    evaluate,
)


def _spec(name: str, body: dict, domain: str) -> dict:
    return {
        "name": name,
        "body": body,
        "input_type": domain,
        "output_type": domain,
        "capabilities": ["compute.pure"],
    }


def test_same_contract_accepts_integer_and_text_capabilities():
    runtime = CrossDomainRuntime()
    int_body = {"op": "seq_unary", "fn": "abs_each", "arg": {"op": "input"}}
    int_result = runtime.admit(
        _spec("absolute_values", int_body, "seq<int>"),
        (((-2, 4), (2, 4)),),
        (((-8, 1), (8, 1)),),
        (-3, 5),
        (3, 5),
    )
    assert int_result.accepted

    text_body = {
        "op": "text_unary",
        "fn": "upper",
        "arg": {"op": "text_unary", "fn": "trim", "arg": {"op": "input"}},
    }
    text_result = runtime.admit(
        _spec("trim_upper", text_body, "text"),
        ((" hello ", " HELLO "),),
        ((" qwen ", " QWEN "),),
        " world ",
        " WORLD ",
    )
    assert text_result.accepted
    assert runtime.execute("trim_upper", " agi ") == "AGI"


def test_cross_domain_type_mismatch_is_rejected():
    body = {"op": "text_unary", "fn": "upper", "arg": {"op": "input"}}
    result = CrossDomainRuntime().admit(
        _spec("wrong_domain", body, "seq<int>"),
        (((1, 2), (1, 2)),),
        (((3,), (3,)),),
        (4,),
        (4,),
    )
    assert not result.accepted
    assert result.reason.startswith("rejected:")


def test_text_runtime_has_no_host_code_path():
    body = {"op": "text_replace", "old": " ", "new": "_", "arg": {"op": "input"}}
    assert evaluate(body, "a b", "text") == "a_b"


def test_pair_domain_has_independent_semantics():
    body = {"op": "pair_unary", "fn": "sort_right", "arg": {"op": "input"}}
    value = ((3, 1), (1, 9), (2, 0))
    assert evaluate(body, value, "seq<pair<int,int>>") == ((2, 0), (3, 1), (1, 9))