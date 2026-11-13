import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_loop import StaticPlanner, TaskExecutor  # noqa: E402
from episodic_trace import EpisodicStore  # noqa: E402
from safety import SafetyGate  # noqa: E402
from task_graph import PlanVerifier, TaskGraph, TaskStep  # noqa: E402
from tools import Tool, calculator  # noqa: E402


def test_planner_is_proposal_only_and_executor_records_verified_episode():
    plan = TaskGraph(
        goal="calculate 4 times 11",
        steps=(
            TaskStep("calculate", "calculate", tool="calculator", args={"expression": "4*11"}),
        ),
    )
    planner = StaticPlanner({plan.goal: plan})
    proposed = planner.propose(plan.goal)
    assert proposed == plan

    episodes = EpisodicStore()
    report = TaskExecutor(
        {"calculator": calculator},
        SafetyGate(),
        PlanVerifier(),
        episodes,
    ).execute(proposed, "episode-1")
    assert report.accepted is True
    assert episodes.search("calculate")[0].verified is True


def test_sensitive_action_is_denied_without_approval():
    sensitive = Tool("send", "send", lambda args: "sent", sensitive=True)
    plan = TaskGraph(
        goal="send",
        steps=(TaskStep("send", "send", tool="send", sensitive=True),),
    )
    report = TaskExecutor(
        {"send": sensitive},
        SafetyGate(),
        PlanVerifier(),
    ).execute(plan)
    assert report.accepted is False
    assert "failed" in report.reason or "approved" in report.reason


def test_unknown_tool_cannot_become_a_verified_episode():
    plan = TaskGraph(
        goal="unknown",
        steps=(TaskStep("unknown", "unknown", tool="does_not_exist"),),
    )
    episodes = EpisodicStore()
    report = TaskExecutor(
        {},
        SafetyGate(),
        PlanVerifier(),
        episodes,
    ).execute(plan, "episode-unknown")
    assert report.accepted is False
    assert episodes.episodes[0].verified is False