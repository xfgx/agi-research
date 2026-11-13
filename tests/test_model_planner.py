import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_planner import ModelPlanner  # noqa: E402
from cognitive_loop import TaskExecutor  # noqa: E402
from episodic_trace import EpisodicStore  # noqa: E402
from safety import SafetyGate  # noqa: E402
from task_graph import PlanVerifier  # noqa: E402
from tools import Tool, calculator  # noqa: E402


class FixedModel:
    def __init__(self, output):
        self.output = output

    def generate(self, instructions, messages):
        return self.output


def test_model_planner_returns_validated_proposal_only():
    goal = "calculate 4 times 11"
    model = FixedModel(
        '{"goal":"calculate 4 times 11","steps":['
        '{"step_id":"calc","action":"calculate","tool":"calculator",'
        '"args":{"expression":"4*11"},"depends_on":[]}]}'
    )
    graph = ModelPlanner(model, {"calculator": calculator}).propose(goal)
    assert graph is not None
    assert graph.step("calc").sensitive is False


def test_model_cannot_grant_sensitive_authority_or_use_unknown_tool():
    sensitive = Tool("send", "send", lambda args: "sent", sensitive=True)
    goal = "send message"
    model = FixedModel(
        '{"goal":"send message","steps":['
        '{"step_id":"send","action":"send","tool":"send","args":{},'
        '"depends_on":[],"sensitive":false}]}'
    )
    planner = ModelPlanner(model, {"send": sensitive})
    assert planner.propose(goal) is None
    assert "unexpected" in planner.last_error

    unknown = FixedModel(
        '{"goal":"send message","steps":['
        '{"step_id":"send","action":"send","tool":"shell",'
        '"args":{},"depends_on":[]}]}'
    )
    planner = ModelPlanner(unknown, {"send": sensitive})
    assert planner.propose(goal) is None
    assert "unknown tool" in planner.last_error


def test_model_planner_rejects_goal_mismatch_and_malformed_json():
    goal = "calculate 4 times 11"
    mismatch = FixedModel('{"goal":"different","steps":[]}')
    planner = ModelPlanner(mismatch, {"calculator": calculator})
    assert planner.propose(goal) is None
    assert "does not match" in planner.last_error or "steps" in planner.last_error

    malformed = FixedModel("I will call calculator now")
    planner = ModelPlanner(malformed, {"calculator": calculator})
    assert planner.propose(goal) is None
    assert "JSON object" in planner.last_error


def test_model_proposal_can_enter_executor_only_after_validation():
    goal = "calculate 4 times 11"
    model = FixedModel(
        '{"goal":"calculate 4 times 11","steps":['
        '{"step_id":"calc","action":"calculate","tool":"calculator",'
        '"args":{"expression":"4*11"},"depends_on":[]}]}'
    )
    planner = ModelPlanner(model, {"calculator": calculator})
    graph = planner.propose(goal)
    episodes = EpisodicStore()
    report = TaskExecutor(
        {"calculator": calculator},
        SafetyGate(),
        PlanVerifier(),
        episodes,
    ).execute(graph, "model-episode")
    assert report.accepted is True
    assert episodes.episodes[0].provenance == ("TaskExecutor",)