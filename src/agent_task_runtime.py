"""Vertical integration of planner, tools, verification, and memory.

This is the task-level bridge from the executable runtime to the existing
cognitive components. Model output remains a proposal; TaskExecutor and
SafetyGate retain authority over effects.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Protocol
from cognitive_loop import ConcurrentTaskExecutor
from episodic_trace import EpisodicStore
from memory import Memory
from model_planner import ModelPlanner
from process_executor import ProcessIsolatedTaskExecutor, ProcessLimits, ProcessTool
from safety import SafetyGate
from task_graph import PlanVerifier
from tools import Tool

class TextModel(Protocol):
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str: ...

class _ContextModel:
    def __init__(self, model: TextModel, verified_context: list[str]) -> None:
        self.model = model
        self.verified_context = tuple(verified_context)
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str:
        enriched = list(messages)
        if self.verified_context:
            enriched.append({
                "role": "user",
                "content": "VERIFIED_EPISODE_CONTEXT: " + " | ".join(self.verified_context),
            })
        return self.model.generate(instructions, enriched)

@dataclass(frozen=True)
class IntegratedResult:
    status: str
    reason: str
    episode_id: str
    context_hits: int
    accepted: bool
    sink_results: tuple[tuple[str, str], ...] = ()
    parallel_batches: tuple[tuple[str, ...], ...] = ()

class AgentTaskRuntime:
    """Connect planner -> concurrent executor -> episodes -> semantic memory."""
    def __init__(
        self,
        model: TextModel,
        tools: Mapping[str, Tool],
        gate: SafetyGate | None = None,
        episodes: EpisodicStore | None = None,
        semantic: Memory | None = None,
        max_workers: int = 4,
        process_isolated: bool = False,
        process_limits: ProcessLimits | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.model = model
        self.tools = dict(tools)
        self.gate = gate or SafetyGate()
        self.episodes = episodes or EpisodicStore()
        self.semantic = semantic or Memory()
        self.max_workers = max_workers
        self.process_isolated = process_isolated
        self.process_limits = process_limits or ProcessLimits()

    def run(self, goal: str, episode_id: str) -> IntegratedResult:
        context = self.episodes.search(goal, verified_only=True)
        planner = ModelPlanner(_ContextModel(self.model, [episode.goal for episode in context]), self.tools)
        graph = planner.propose(goal)
        if graph is None:
            return IntegratedResult("abstained", planner.last_error or "planner rejected proposal", episode_id, len(context), False)
        if self.process_isolated:
            process_tools = {
                name: tool
                for name, tool in self.tools.items()
                if isinstance(tool, ProcessTool)
            }
            report = ProcessIsolatedTaskExecutor(
                process_tools,
                self.gate,
                PlanVerifier(),
                limits=self.process_limits,
                episodes=self.episodes,
                max_workers=self.max_workers,
            ).execute(graph, episode_id)
        else:
            report = ConcurrentTaskExecutor(
                self.tools,
                self.gate,
                PlanVerifier(),
                self.episodes,
                max_workers=self.max_workers,
            ).execute(graph, episode_id)
        sink_results = tuple(
            (result.step_id, result.output) for result in report.sink_results
        )
        if report.accepted:
            self.semantic.remember("verified:" + goal.strip().lower(), episode_id)
            return IntegratedResult(
                "completed",
                report.reason,
                episode_id,
                len(context),
                True,
                sink_results,
                report.parallel_batches,
            )
        return IntegratedResult(
            "abstained",
            report.reason,
            episode_id,
            len(context),
            False,
            sink_results,
            report.parallel_batches,
        )
