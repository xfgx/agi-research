from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_loop import TaskExecutor
from memory import Memory
from model_planner import ModelPlanner
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskStep
from tools import calculator, make_memory_tools


def test_model_planner_rejects_extra_tool_arguments():
    class Model:
        def generate(self, instructions, messages):
            return '{"goal":"compute 2 + 3","steps":[{"step_id":"s","action":"calculate","tool":"calculator","args":{"expression":"2 + 3","unsafe":"x"},"depends_on":[]}]}'

    planner = ModelPlanner(Model(), {"calculator": calculator})
    assert planner.propose("compute 2 + 3") is None
    assert "exactly" in (planner.last_error or "")


def test_executor_rejects_invalid_static_plan_before_tool_call():
    graph = TaskGraph("compute", (TaskStep("s", "calculate", "calculator", {"expression": "2 + 3", "extra": "x"}),))
    report = TaskExecutor({"calculator": calculator}, SafetyGate(), PlanVerifier()).execute(graph)
    assert not report.accepted
    assert report.results[0].output.startswith("invalid tool arguments:")


def test_memory_tools_are_typed_and_round_trip():
    memory = Memory()
    tools = make_memory_tools(memory)
    tools["remember"].run({"key": "answer", "value": "5"})
    assert tools["recall"].run({"key": "answer"}) == "5"
    try:
        tools["recall"].run({"key": "answer", "extra": "no"})
    except ValueError:
        pass
    else:
        raise AssertionError("unexpected memory argument was accepted")


def test_recall_unknown_is_not_a_verified_success():
    memory = Memory()
    recall = make_memory_tools(memory)["recall"]
    graph = TaskGraph("retrieve", (TaskStep("s", "retrieve", "recall", {"key": "missing"}),))
    report = TaskExecutor({"recall": recall}, SafetyGate(), PlanVerifier()).execute(graph)
    assert not report.accepted
    assert report.results[0].output == "tool output failed verification"
