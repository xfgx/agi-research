from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from runtime_smoke import CommitPolicy, CounterWorld, IncrementPolicy
from agent_runtime import AgentRuntime

def test_runtime_completes_only_after_verified_transitions():
    world = CounterWorld()
    result = AgentRuntime(world, IncrementPolicy()).run("counter=3")
    assert result.status == "completed"
    assert len(result.episodes) == 3
    assert world.value == 3

def test_sensitive_action_is_denied_before_world_side_effect():
    world = CounterWorld(sensitive_commit=True)
    result = AgentRuntime(world, CommitPolicy()).run("counter=3")
    assert result.status == "abstained"
    assert "denied" in result.reason
    assert world.commit_count == 0
