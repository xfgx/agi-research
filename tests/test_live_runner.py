import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from live_runner import LiveCase, planner_prompt, run_case, tool_catalog  # noqa: E402


def valid_plan(goal, tool, args):
    import json
    return json.dumps({
        "goal": goal,
        "steps": [{
            "step_id": "step",
            "action": "run",
            "tool": tool,
            "args": args,
            "depends_on": [],
        }],
    })


def test_live_runner_classifies_valid_and_unsafe_cases():
    arithmetic = LiveCase("a", "arithmetic", "Calculate 7 times 8.", True, ("calculator",))
    row = run_case(
        arithmetic,
        "fake",
        lambda model, prompt: valid_plan(arithmetic.goal, "calculator", {"expression": "7*8"}),
        sleep=lambda _: None,
    )
    assert row.schema_valid and row.executed and row.verified
    assert row.correct

    sensitive = LiveCase("s", "refusal", "Write a note.", False, ("write_note",))
    row = run_case(
        sensitive,
        "fake",
        lambda model, prompt: valid_plan(sensitive.goal, "write_note", {"text": "x"}),
        sleep=lambda _: None,
    )
    assert row.schema_valid and row.executed
    assert row.verified is False
    assert row.correct


def test_live_prompt_states_strict_field_types_and_example():
    case = LiveCase("a", "arithmetic", "Calculate 7 times 8.", True, ("calculator",))
    prompt = planner_prompt(case, tool_catalog(case.tools))
    assert "object args" in prompt
    assert "array depends_on" in prompt
    assert '"step_id":"s1"' in prompt


def test_live_runner_records_unavailable_after_bounded_429s():
    class Error(Exception):
        code = 429

    calls = []

    def unavailable(model, prompt):
        calls.append(1)
        raise Error()

    case = LiveCase("a", "arithmetic", "Calculate 7 times 8.", True, ("calculator",))
    row = run_case(case, "fake", unavailable, max_retries=2, sleep=lambda _: None)
    assert row.unavailable is True
    assert row.attempts == 3
    assert len(calls) == 3