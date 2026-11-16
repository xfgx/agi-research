import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from episodic_trace import Episode, EpisodicStore  # noqa: E402
from task_graph import (  # noqa: E402
    PlanVerifier,
    StepResult,
    TaskGraph,
    TaskGraphError,
    TaskStep,
)
from world_model import ExactOutcomeModel  # noqa: E402


def graph():
    return TaskGraph(
        goal="retrieve and summarize",
        steps=(
            TaskStep("retrieve", "retrieve documents", tool="search"),
            TaskStep(
                "summarize",
                "summarize results",
                tool="summarize",
                args={"style": "brief"},
                depends_on=("retrieve",),
            ),
        ),
    )


def test_task_graph_orders_dependencies_and_verifies_results():
    plan = graph()
    assert plan.topological_order() == ("retrieve", "summarize")
    verification = PlanVerifier().verify(
        plan,
        (
            StepResult("retrieve", True, "documents"),
            StepResult("summarize", True, "summary"),
        ),
    )
    assert verification.accepted is True


def test_sensitive_step_requires_explicit_approval():
    plan = TaskGraph(
        goal="send message",
        steps=(TaskStep("send", "send message", tool="mail", sensitive=True),),
    )
    result = PlanVerifier().verify(plan, (StepResult("send", True, "sent"),))
    assert result.accepted is False
    assert "approved" in result.reason


def test_graph_rejects_cycles():
    try:
        TaskGraph(
            goal="cycle",
            steps=(
                TaskStep("a", "a", depends_on=("b",)),
                TaskStep("b", "b", depends_on=("a",)),
            ),
        )
    except TaskGraphError as exc:
        assert "cycle" in str(exc)
    else:
        raise AssertionError("cyclic graph was accepted")


def test_episodic_store_defaults_to_verified_episodes():
    plan = graph()
    store = EpisodicStore()
    store.append(Episode("untrusted", "retrieve policies", plan, (), False))
    store.append(Episode("trusted", "retrieve policies", plan, (), True))
    assert [item.episode_id for item in store.search("policies")] == ["trusted"]
    assert len(store.search("policies", verified_only=False)) == 2


def test_world_model_abstains_on_unknown_and_conflict():
    model = ExactOutcomeModel()
    model.observe("search", {"q": "refund"}, "doc-1", verified=True)
    assert model.predict("search", {"q": "refund"}).output == "doc-1"
    assert model.predict("search", {"q": "other"}).output is None
    model.observe("search", {"q": "refund"}, "doc-2", verified=True)
    assert model.predict("search", {"q": "refund"}).output is None


def test_verifier_rejects_results_for_unplanned_steps():
    plan = TaskGraph(
        goal="one step",
        steps=(TaskStep("planned", "planned"),),
    )
    verification = PlanVerifier().verify(
        plan,
        (
            StepResult("planned", True, "ok"),
            StepResult("injected", True, "untrusted"),
        ),
    )
    assert verification.accepted is False
    assert "unexpected" in verification.reason