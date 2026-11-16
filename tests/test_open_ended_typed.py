from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_ended_typed import (  # noqa: E402
    OpenEndedTypedRuntime,
    CapabilityError,
    evaluate,
    parse_spec,
)


def _spec(body: dict, capabilities: list[str] | None = None) -> dict:
    return {
        "name": "invented_capability",
        "body": body,
        "input_type": "seq<int>",
        "output_type": "seq<int>",
        "capabilities": capabilities or ["compute.pure"],
    }


def test_model_authored_name_is_not_a_registry_entry():
    body = {
        "op": "unary_seq",
        "fn": "abs_each",
        "arg": {"op": "input"},
    }
    runtime = OpenEndedTypedRuntime()
    evidence = runtime.admit(
        _spec(body),
        (((-3, 2, -1), (3, 2, 1)),),
        (((-7, 4), (7, 4)),),
        (-2, 9),
        (2, 9),
    )
    assert evidence.accepted
    assert runtime.execute("invented_capability", (-5, 2)) == (5, 2)


def test_typed_composition_can_use_nodes_not_in_old_operation_registry():
    body = {
        "op": "map_pair",
        "fn": "max",
        "arg": {
            "op": "pairwise",
            "arg": {"op": "unary_seq", "fn": "abs_each", "arg": {"op": "input"}},
        },
    }
    assert evaluate(body, (-3, 2, -5)) == (3, 5)


def test_model_can_introduce_parameters_without_a_new_registry_entry():
    body = {
        "op": "map_each",
        "fn": "clamp",
        "lo": -2,
        "hi": 3,
        "arg": {"op": "input"},
    }
    assert evaluate(body, (-9, -1, 2, 8)) == (-2, -1, 2, 3)


def test_ungranted_effect_is_rejected_before_execution():
    body = {"op": "input"}
    runtime = OpenEndedTypedRuntime()
    evidence = runtime.admit(
        _spec(body, ["compute.pure", "world.write"]),
        ((((1, 2), (1, 2))),),
        ((((3,), (3,))),),
        (4,),
        (4,),
    )
    assert not evidence.accepted
    assert evidence.reason == "capability_grant_denied"


def test_unknown_host_code_and_bad_types_fail_closed():
    try:
        parse_spec(_spec({"op": "python", "source": "__import__('os').system('id')"}))
    except CapabilityError:
        pass
    else:
        raise AssertionError("unknown host-language node was accepted")

    try:
        evaluate(
            {
                "op": "map_pair",
                "fn": "add",
                "arg": {"op": "input"},
            },
            (1, 2),
        )
    except CapabilityError as exc:
        assert "pairwise" in str(exc)
    else:
        raise AssertionError("ill-typed composition was accepted")