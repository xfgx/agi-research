import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_loop import TaskExecutor  # noqa: E402
from episodic_trace import EpisodicStore  # noqa: E402
from model_planner import ModelPlanner  # noqa: E402
from plan_repair import ModelPlanRepairer, RepairLoop  # noqa: E402
from safety import SafetyGate  # noqa: E402
from task_graph import PlanVerifier, TaskGraph, TaskStep  # noqa: E402
from tools import calculator  # noqa: E402


class RepairModel:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    def generate(self, instructions, messages):
        self.calls += 1
        return self.output


def initial_bad_plan():
    return TaskGraph(
        goal="calculate safely",
        steps=(
            TaskStep(
                "calc",
                "calculate",
                tool="calculator",
                args={"expression": "1/0"},
            ),
        ),
    )


def test_repair_is_constrained_and_can_recover_one_failed_plan():
    model = RepairModel(
        '{"goal":"calculate safely","steps":['
        '{"step_id":"calc","action":"calculate","tool":"calculator",'
        '"args":{"expression":"4*11"},"depends_on":[]}]}'
    )
    planner = ModelPlanner(model, {"calculator": calculator})
    episodes = EpisodicStore()
    loop = RepairLoop(
        TaskExecutor({"calculator": calculator}, SafetyGate(), PlanVerifier(), episodes),
        ModelPlanRepairer(planner),
    )
    result = loop.run("calculate safely", initial_bad_plan(), "repair")
    assert result.final.accepted is True
    assert result.repairs == 1
    assert episodes.episodes[0].verified is False
    assert episodes.episodes[1].verified is True


def test_repair_cannot_introduce_unknown_tool():
    model = RepairModel(
        '{"goal":"calculate safely","steps":['
        '{"step_id":"calc","action":"calculate","tool":"shell",'
        '"args":{},"depends_on":[]}]}'
    )
    planner = ModelPlanner(model, {"calculator": calculator})
    repairer = ModelPlanRepairer(planner)
    assert repairer.repair("calculate safely", initial_bad_plan(), "step failed: calc") is None


def test_repair_loop_has_a_hard_attempt_bound():
    model = RepairModel(
        '{"goal":"calculate safely","steps":['
        '{"step_id":"calc","action":"calculate","tool":"calculator",'
        '"args":{"expression":"1/0"},"depends_on":[]}]}'
    )
    planner = ModelPlanner(model, {"calculator": calculator})
    episodes = EpisodicStore()
    loop = RepairLoop(
        TaskExecutor({"calculator": calculator}, SafetyGate(), PlanVerifier(), episodes),
        ModelPlanRepairer(planner),
        max_repairs=2,
    )
    result = loop.run("calculate safely", initial_bad_plan(), "bounded")
    assert result.final.accepted is False
    assert result.repairs == 2
    assert model.calls == 2