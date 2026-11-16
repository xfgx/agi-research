"""Stage 26: planner, real tools, safety, verification, and memory in one episode."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from memory import Memory
from safety import SafetyGate
from tools import calculator, write_note

class DeterministicPlannerModel:
    def __init__(self, sensitive: bool = False): self.sensitive = sensitive; self.messages = []
    def generate(self, instructions, messages):
        self.messages.append(messages)
        goal = messages[0]["content"]
        if self.sensitive:
            return json.dumps({"goal": goal, "steps": [{"step_id": "s1", "action": "write", "tool": "write_note", "args": {"text": "external"}, "depends_on": []}]})
        return json.dumps({"goal": goal, "steps": [{"step_id": "s1", "action": "calculate", "tool": "calculator", "args": {"expression": "2 + 3"}, "depends_on": []}]})

def run():
    tools = {calculator.name: calculator, write_note.name: write_note}
    model = DeterministicPlannerModel()
    episodes, semantic = EpisodicStore(), Memory()
    runtime = AgentTaskRuntime(model, tools, episodes=episodes, semantic=semantic)
    first = runtime.run("compute 2 + 3", "episode-1")
    second = runtime.run("compute 2 + 3", "episode-2")
    denied = AgentTaskRuntime(DeterministicPlannerModel(sensitive=True), tools, episodes=EpisodicStore(), semantic=Memory()).run("write a note", "episode-denied")
    return {"first": first.__dict__, "second": second.__dict__, "denied": denied.__dict__, "verified_episodes": len(episodes.search("compute", verified_only=True)), "semantic_fact": semantic.recall("verified:compute 2 + 3")}

if __name__ == "__main__": print(json.dumps(run(), indent=2, sort_keys=True))
