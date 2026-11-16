"""Stage 25: execute the actual observe/propose/gate/verify loop."""
from __future__ import annotations
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_runtime import ActionProposal, AgentRuntime, Observation, Policy, Transition
from safety import SafetyGate
from tools import Tool

class CounterWorld:
    def __init__(self, sensitive_commit: bool = False) -> None:
        self.value = 0
        self.sensitive_commit = sensitive_commit
        self.commit_count = 0
    def observe(self): return Observation(str(self.value), {"counter": self.value})
    def is_goal(self, goal, observation): return goal == "counter=3" and observation.data["counter"] == 3
    def tools(self):
        return {
            "increment": Tool("increment", "increment local counter", lambda args: "ok", False),
            "commit": Tool("commit", "external commit", lambda args: "committed", self.sensitive_commit),
        }
    def step(self, action):
        if action.name == "increment": self.value += 1
        elif action.name == "commit": self.commit_count += 1
        else: raise ValueError("unknown action")
        return Transition(self.observe(), {"changed": action.name})
    def verify(self, before, action, transition):
        if action.name == "increment": return transition.observation.data["counter"] == before.data["counter"] + 1
        return False

@dataclass
class IncrementPolicy:
    def propose(self, goal, observation, episodes):
        if observation.data["counter"] < 3: return ActionProposal("increment")
        return None

@dataclass
class CommitPolicy:
    def propose(self, goal, observation, episodes): return ActionProposal("commit")

def run():
    world = CounterWorld()
    result = AgentRuntime(world, IncrementPolicy()).run("counter=3")
    denied_world = CounterWorld(sensitive_commit=True)
    denied = AgentRuntime(denied_world, CommitPolicy()).run("counter=3",)
    return {
        "runtime_status": result.status,
        "runtime_steps": len(result.episodes),
        "counter": world.value,
        "denied_status": denied.status,
        "denied_reason": denied.reason,
        "commit_side_effects": denied_world.commit_count,
    }

if __name__ == "__main__": print(json.dumps(run(), indent=2, sort_keys=True))
