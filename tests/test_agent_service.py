from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_service import AutonomousAgent, JsonSessionStore
from self_generated_modules import ModuleLibrary
from safety import SafetyGate

class FakeModel:
    def __init__(self): self.calls = 0
    def generate(self, instructions, messages):
        self.calls += 1
        if self.calls == 1:
            return 'ACTION: remember {"key":"answer","value":"42"}'
        if self.calls == 2:
            return 'ACTION: recall {"key":"answer"}'
        return 'FINAL: The stored answer is 42.'

def test_persistent_autonomous_session(tmp_path):
    store = JsonSessionStore(tmp_path / "session.json")
    first = AutonomousAgent(FakeModel(), store, "s1", tmp_path).run("remember and retrieve answer")
    assert first.status == "completed"
    assert first.actions == ("remember", "recall")
    assert first.active_modules == ("memory", "workspace")
    second = AutonomousAgent(FakeModel(), store, "s1", tmp_path)
    assert second.state.facts["answer"] == "42"
    assert second.store.path.exists()

def test_workspace_escape_is_rejected(tmp_path):
    class EscapeModel:
        def generate(self, instructions, messages):
            return 'ACTION: read_file {"path":"../outside"}'
    result = AutonomousAgent(EscapeModel(), JsonSessionStore(tmp_path / "s.json"), "s", tmp_path).run("read outside")
    assert result.status == "abstained" or result.actions == ("read_file",)

def test_missing_goal_abstains(tmp_path):
    result = AutonomousAgent(FakeModel(), JsonSessionStore(tmp_path / "s.json"), "s", tmp_path).run(" ")
    assert result.status == "abstained"

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_persistent_autonomous_session(Path(d))
        test_workspace_escape_is_rejected(Path(d))
        test_missing_goal_abstains(Path(d))
    print("PASS agent service tests")


def test_success_creates_pending_module(tmp_path):
    library = ModuleLibrary(tmp_path / "modules.json")
    result = AutonomousAgent(
        FakeModel(),
        JsonSessionStore(tmp_path / "session.json"),
        "s2",
        tmp_path,
        module_library=library,
    ).run("remember and retrieve answer")
    assert result.generated_candidate is not None
    assert result.generated_candidate in library.pending
    assert result.generated_candidate not in library.verified


def test_new_work_type_sort_numbers(tmp_path):
    class SortModel:
        def __init__(self): self.calls = 0
        def generate(self, instructions, messages):
            self.calls += 1
            if self.calls == 1:
                return 'ACTION: sort_numbers {"values":"3,1,2"}'
            return 'FINAL: 1,2,3'
    result = AutonomousAgent(
        SortModel(),
        JsonSessionStore(tmp_path / "sort.json"),
        "sort",
        tmp_path,
    ).run("sort 3,1,2")
    assert result.status == "completed"
    assert result.actions == ("sort_numbers",)
    assert result.answer == "1,2,3"


def test_runtime_records_generic_composed_capability(tmp_path):
    class ComposeModel:
        def __init__(self): self.calls = 0
        def generate(self, instructions, messages):
            self.calls += 1
            if self.calls == 1:
                return 'ACTION: sort_numbers {"values":"3,1,2"}'
            if self.calls == 2:
                return 'ACTION: reverse_numbers {"values":"1,2,3"}'
            return "FINAL: 3,2,1"

    library = ModuleLibrary(tmp_path / "modules.json")
    result = AutonomousAgent(
        ComposeModel(),
        JsonSessionStore(tmp_path / "session.json"),
        "compose",
        tmp_path,
        module_library=library,
    ).run("sort the values and then reverse the sequence")
    assert result.status == "completed"
    assert result.actions == ("sort_numbers", "reverse_numbers")
    candidate = library.pending[result.generated_candidate]
    assert candidate.abstract_operations == ("sort_sequence", "reverse_sequence")
    assert candidate.operation_contracts[0].output_type == "delimited_integer_sequence"
    assert [step.step_id for step in candidate.composition] == ["step_0", "step_1"]


def test_runtime_records_branch_and_merge_dependencies(tmp_path):
    class DagModel:
        def __init__(self): self.calls = 0
        def generate(self, instructions, messages):
            self.calls += 1
            if self.calls == 1:
                return 'ACTION: sort_numbers {"__step_id":"step_0","__depends_on":[],"values":"3,1,2"}'
            if self.calls == 2:
                return 'ACTION: unique_numbers {"__step_id":"step_1","__depends_on":["step_0"],"values":"1,2,3"}'
            if self.calls == 3:
                return 'ACTION: reverse_numbers {"__step_id":"step_2","__depends_on":["step_0"],"values":"1,2,3"}'
            if self.calls == 4:
                return 'ACTION: merge_numbers {"__step_id":"step_3","__depends_on":["step_1","step_2"],"left":"1,2,3","right":"3,2,1"}'
            return "FINAL: 1,2,3,3,2,1"

    library = ModuleLibrary(tmp_path / "modules.json")
    result = AutonomousAgent(
        DagModel(),
        JsonSessionStore(tmp_path / "session.json"),
        "dag",
        tmp_path,
        module_library=library,
    ).run("build two branches and merge them")
    assert result.status == "completed"
    assert result.operation_dependencies == ((), (0,), (0,), (1, 2))
    candidate = library.pending[result.generated_candidate]
    assert candidate.composition[3].depends_on == ("step_1", "step_2")
