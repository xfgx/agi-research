"""Adaptive, bounded deliberation around the executable task runtime.

The archive's useful transferable idea is not its visual neuron graph: it is the
policy that spends more search only when the current proposal is unresolved.
This module makes that policy explicit without granting the model authority.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

from agent_task_runtime import AgentTaskRuntime, IntegratedResult
from episodic_trace import EpisodicStore
from memory import Memory
from safety import SafetyGate
from tools import Tool


class TextModel(Protocol):
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str: ...


class _BudgetedModel:
    def __init__(self, model: TextModel, budget: int, attempt: int) -> None:
        self.model = model
        self.budget = budget
        self.attempt = attempt

    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str:
        prefix = (
            f"DELIBERATION_ATTEMPT={self.attempt}; SEARCH_BUDGET={self.budget}. "
            "Re-evaluate the requested goal before proposing a plan. "
            "The budget is a reasoning allowance, not permission to add tools, "
            "change the goal, or bypass verification."
        )
        return self.model.generate(prefix + "\n" + instructions, messages)


@dataclass(frozen=True)
class DeliberationResult:
    status: str
    reason: str
    accepted: bool
    attempts: int
    budgets: tuple[int, ...]
    context_hits: int
    episode_ids: tuple[str, ...]
    final: IntegratedResult


@dataclass
class AdaptiveDeliberator:
    """Retry unresolved proposals with a bounded geometrically growing budget."""

    model: TextModel
    tools: Mapping[str, Tool]
    gate: SafetyGate | None = None
    episodes: EpisodicStore | None = None
    semantic: Memory | None = None
    max_attempts: int = 3
    max_budget: int = 8

    def run(self, goal: str, episode_id: str) -> DeliberationResult:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.max_budget < 1:
            raise ValueError("max_budget must be positive")

        episodes = self.episodes or EpisodicStore()
        semantic = self.semantic or Memory()
        budgets: list[int] = []
        episode_ids: list[str] = []
        last: IntegratedResult | None = None
        for index in range(self.max_attempts):
            budget = min(self.max_budget, 2 ** index)
            budgets.append(budget)
            attempt_id = f"{episode_id}:attempt-{index + 1}"
            episode_ids.append(attempt_id)
            runtime = AgentTaskRuntime(
                _BudgetedModel(self.model, budget, index + 1),
                self.tools,
                gate=self.gate,
                episodes=episodes,
                semantic=semantic,
            )
            last = runtime.run(goal, attempt_id)
            if last.accepted:
                return DeliberationResult(
                    "completed", last.reason, True, index + 1, tuple(budgets),
                    last.context_hits, tuple(episode_ids), last,
                )

        assert last is not None
        return DeliberationResult(
            "abstained", last.reason, False, len(budgets), tuple(budgets),
            last.context_hits, tuple(episode_ids), last,
        )

@dataclass
class FixedBudgetDeliberator:
    """One proposal with a fixed reasoning budget, for an honest baseline."""

    model: TextModel
    tools: Mapping[str, Tool]
    budget: int = 2
    gate: SafetyGate | None = None
    episodes: EpisodicStore | None = None
    semantic: Memory | None = None

    def run(self, goal: str, episode_id: str) -> DeliberationResult:
        if self.budget < 1:
            raise ValueError("budget must be positive")
        episodes = self.episodes or EpisodicStore()
        semantic = self.semantic or Memory()
        attempt_id = f"{episode_id}:attempt-1"
        runtime = AgentTaskRuntime(
            _BudgetedModel(self.model, self.budget, 1),
            self.tools,
            gate=self.gate,
            episodes=episodes,
            semantic=semantic,
        )
        result = runtime.run(goal, attempt_id)
        return DeliberationResult(
            result.status, result.reason, result.accepted, 1, (self.budget,),
            result.context_hits, (attempt_id,), result,
        )
