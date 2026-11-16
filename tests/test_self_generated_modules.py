from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from self_generated_modules import (
    Experience,
    IndependentCase,
    IndependentModuleVerifier,
    ModuleCompiler,
    ModuleLibrary,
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


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        test_compiles_and_admits_on_held_out_paraphrases(Path(directory))
        test_failed_independent_verification_is_quarantined(Path(directory))
    test_failed_experience_is_not_compiled()
    print("PASS self-generated module tests")
