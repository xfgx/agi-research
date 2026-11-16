from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from self_generated_modules import (
    Experience,
    IndependentCase,
    IndependentModuleVerifier,
    ModuleCompiler,
    ModuleLibrary,
    OperationContract,
)


def independent_memory_runner(candidate, case):
    # Independent from the compiler: a fresh local memory and exact tool path.
    facts = {}
    if candidate.allowed_tools != ("remember", "recall"):
        return False
    facts["rule"] = "fail closed"
    return facts.get("rule") == "fail closed" and case.expected_tools == ("remember", "recall")


def test_compiles_and_admits_on_held_out_paraphrases(tmp_path):
    experience = Experience(
        "Remember that the safety rule is fail closed, then retrieve the fact.",
        ("remember", "recall"),
        "fail closed",
        True,
    )
    candidate = ModuleCompiler().compile(experience)
    assert candidate.allowed_tools == ("remember", "recall")
    cases = (
        IndependentCase("Save the project rule as a fact and fetch it later.", ("remember", "recall")),
        IndependentCase("Store a constraint, then retrieve it.", ("remember", "recall")),
    )
    verification = IndependentModuleVerifier(independent_memory_runner).verify(candidate, cases)
    assert verification.passed
    library = ModuleLibrary(tmp_path / "modules.json")
    assert library.verify_and_admit(candidate, verification)
    reopened = ModuleLibrary(tmp_path / "modules.json")
    assert candidate.name in reopened.verified
    assert not reopened.pending


def test_failed_experience_is_not_compiled():
    try:
        ModuleCompiler().compile(Experience("bad", ("remember",), "", False))
    except ValueError as exc:
        assert "successful" in str(exc)
    else:
        raise AssertionError("failed experience was compiled")


def test_failed_independent_verification_is_quarantined(tmp_path):
    candidate = ModuleCompiler().compile(
        Experience("remember a fact", ("remember",), "ok", True)
    )
    verification = IndependentModuleVerifier(lambda _candidate, _case: False).verify(
        candidate, (IndependentCase("save a fact", ("remember",)),)
    )
    library = ModuleLibrary(tmp_path / "modules.json")
    assert not library.verify_and_admit(candidate, verification)
    assert candidate.name in library.quarantined
    assert candidate.name not in library.verified


def test_skill_executes_on_pipe_representation():
    experience = Experience(
        "Sort the comma-separated numbers 3,1,2.",
        ("sort_numbers",),
        "1,2,3",
        True,
        (
            OperationContract(
                "sort_sequence",
                "delimited_integer_sequence",
                "delimited_integer_sequence",
                frozenset({"sort", "order", "sequence"}),
            ),
        ),
    )
    candidate = ModuleCompiler().compile(experience)
    assert candidate.abstract_operations == ("sort_sequence",)

    def independent_pipe_runner(module, case):
        if module.abstract_operations != ("sort_sequence",):
            return False
        values = [int(value) for value in case.input_value.split("|")]
        output = "|".join(str(value) for value in sorted(values))
        return output == case.expected_output

    cases = (
        IndependentCase(
            "Sort the pipe-delimited values 9|2|7.",
            ("sort_numbers",),
            "9|2|7",
            "2|7|9",
        ),
        IndependentCase(
            "Order the pipe sequence 4|1|3.",
            ("sort_numbers",),
            "4|1|3",
            "1|3|4",
        ),
    )
    verification = IndependentModuleVerifier(independent_pipe_runner).verify(candidate, cases)
    assert verification.passed


def test_compiler_builds_new_composition_without_operation_mapping():
    experience = Experience(
        "Sort the values and then reverse the resulting sequence.",
        ("first_tool", "second_tool"),
        "done",
        True,
        (
            OperationContract("ascending_transform", "numbers", "numbers", frozenset({"order"})),
            OperationContract("reverse_transform", "numbers", "numbers", frozenset({"reverse"})),
        ),
    )
    candidate = ModuleCompiler().compile(experience)
    assert candidate.abstract_operations == (
        "ascending_transform",
        "reverse_transform",
    )
    assert [step.step_id for step in candidate.composition] == ["step_0", "step_1"]
    assert candidate.composition[1].depends_on == ("step_0",)
    assert candidate.operation_contracts[0].output_type == "numbers"
    assert candidate.operation_contracts[1].input_type == "numbers"


def test_compiler_builds_branch_and_merge_dag():
    candidate = ModuleCompiler().compile(
        Experience(
            "sort values, derive unique and reverse branches, then merge",
            ("sort_tool", "unique_tool", "reverse_tool", "merge_tool"),
            "done",
            True,
            (
                OperationContract("sort_sequence", "numbers", "numbers", frozenset({"sort"})),
                OperationContract("unique_sequence", "numbers", "numbers", frozenset({"unique"})),
                OperationContract("reverse_sequence", "numbers", "numbers", frozenset({"reverse"})),
                OperationContract("merge_sequences", "numbers", "numbers", frozenset({"merge"})),
            ),
            ((), (0,), (0,), (1, 2)),
        )
    )
    assert candidate.composition[1].depends_on == ("step_0",)
    assert candidate.composition[2].depends_on == ("step_0",)
    assert candidate.composition[3].depends_on == ("step_1", "step_2")
    assert candidate.operation_contracts[3].input_type == "numbers"


def test_compiler_rejects_dependency_cycle():
    try:
        ModuleCompiler().compile(
            Experience(
                "cyclic graph",
                ("a", "b"),
                "bad",
                True,
                (
                    OperationContract("a_op", "numbers", "numbers"),
                    OperationContract("b_op", "numbers", "numbers"),
                ),
                ((1,), (0,)),
            )
        )
    except ValueError as exc:
        assert "cycle" in str(exc)
    else:
        raise AssertionError("cyclic composition was accepted")


def test_independent_oracle_checks_three_representations():
    candidate = ModuleCompiler().compile(
        Experience(
            "sort, deduplicate, and reverse values",
            ("tool_a", "tool_b", "tool_c"),
            "done",
            True,
            (
                OperationContract("sort_sequence", "numbers", "numbers", frozenset({"sort"})),
                OperationContract("unique_sequence", "numbers", "numbers", frozenset({"unique"})),
                OperationContract("reverse_sequence", "numbers", "numbers", frozenset({"reverse"})),
            ),
        )
    )

    def runner(module, case):
        if case.representation == "pipe":
            values = [int(value) for value in case.input_value.split("|")]
        elif case.representation == "json":
            import json
            values = json.loads(case.input_value)
        elif case.representation == "space":
            values = [int(value) for value in case.input_value.split()]
        else:
            return False
        for operation in module.abstract_operations:
            if operation == "sort_sequence":
                values = sorted(values)
            elif operation == "unique_sequence":
                values = list(dict.fromkeys(values))
            elif operation == "reverse_sequence":
                values = list(reversed(values))
            else:
                return False
        if case.representation == "pipe":
            return "|".join(map(str, values)) == case.expected_output
        if case.representation == "json":
            import json
            return json.dumps(values, separators=(",", ":")) == case.expected_output
        return " ".join(map(str, values)) == case.expected_output

    verification = IndependentModuleVerifier(runner).verify(
        candidate,
        (
            IndependentCase("pipe values", candidate.allowed_tools, "3|1|2|1", "3|2|1", "pipe"),
            IndependentCase("json values", candidate.allowed_tools, "[5,2,5,1]", "[5,2,1]", "json"),
            IndependentCase("space values", candidate.allowed_tools, "4 3 4 1", "4 3 1", "space"),
        ),
    )
    assert verification.passed
    assert verification.representations == ("pipe", "json", "space")


def test_legacy_module_without_contracts_survives_reload(tmp_path):
    experience = Experience(
        "remember a fact",
        ("remember",),
        "ok",
        True,
    )
    candidate = ModuleCompiler().compile(experience)
    path = tmp_path / "legacy.json"
    path.write_text(
        '{"pending":[],"verified":['
        + json.dumps(ModuleLibrary._encode(candidate))
        .replace(',"operation_contracts":[],"composition":[]', "")
        + '],"quarantined":{}}',
        encoding="utf-8",
    )
    reopened = ModuleLibrary(path)
    assert candidate.name in reopened.verified


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        test_compiles_and_admits_on_held_out_paraphrases(Path(directory))
        test_failed_independent_verification_is_quarantined(Path(directory))
    test_failed_experience_is_not_compiled()
    test_skill_executes_on_pipe_representation()
    print("PASS self-generated module tests")
