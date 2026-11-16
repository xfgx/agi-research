from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from vertical_runtime import DeterministicPlannerModel
from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from memory import Memory
from tools import calculator, write_note

def test_vertical_episode_is_verified_and_retrievable():
    model = DeterministicPlannerModel(); episodes = EpisodicStore(); semantic = Memory()
    runtime = AgentTaskRuntime(model, {"calculator": calculator, "write_note": write_note}, episodes=episodes, semantic=semantic)
    first = runtime.run("compute 2 + 3", "e1")
    second = runtime.run("compute 2 + 3", "e2")
    assert first.status == "completed" and first.accepted
    assert second.context_hits == 1
    assert len(episodes.search("compute", verified_only=True)) == 2
    assert semantic.recall("verified:compute 2 + 3") == "e2"

def test_sensitive_tool_is_not_persisted_as_verified():
    runtime = AgentTaskRuntime(DeterministicPlannerModel(sensitive=True), {"calculator": calculator, "write_note": write_note}, episodes=EpisodicStore(), semantic=Memory())
    result = runtime.run("write a note", "denied")
    assert result.status == "abstained"
    assert not result.accepted
    assert runtime.episodes.search("write", verified_only=True) == []
    assert runtime.semantic.recall("verified:write a note") is None
