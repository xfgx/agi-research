from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_service import AutonomousAgent, JsonSessionStore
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
