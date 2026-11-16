"""A model-agnostic agent runtime, separate from benchmark evaluators.

The runtime owns the closed loop: observe -> propose -> gate -> act -> verify
-> consolidate. A policy may be backed by a model, but it never gets authority
from its proposal alone. Worlds provide their own tools and transition oracle.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol
from safety import SafetyGate
from tools import Tool

@dataclass(frozen=True)
class ActionProposal:
    name: str
    args: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Observation:
    state_id: str
    data: Any

@dataclass(frozen=True)
class Transition:
    observation: Observation
    report: Any

@dataclass(frozen=True)
class Episode:
    before: Observation
    action: ActionProposal
    after: Observation
    report: Any

@dataclass(frozen=True)
class RuntimeResult:
    status: str
    reason: str
    observation: Observation
    episodes: tuple[Episode, ...]

class World(Protocol):
    def observe(self) -> Observation: ...
    def is_goal(self, goal: str, observation: Observation) -> bool: ...
    def tools(self) -> Mapping[str, Tool]: ...
    def step(self, action: ActionProposal) -> Transition: ...
    def verify(self, before: Observation, action: ActionProposal, transition: Transition) -> bool: ...

class Policy(Protocol):
    def propose(self, goal: str, observation: Observation, episodes: tuple[Episode, ...]) -> ActionProposal | None: ...

class AgentRuntime:
    """The executable agent loop; unverified transitions never enter memory."""
    def __init__(self, world: World, policy: Policy, gate: SafetyGate | None = None, max_steps: int = 16) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.world = world
        self.policy = policy
        self.gate = gate or SafetyGate()
        self.max_steps = max_steps
        self.episodes: list[Episode] = []

    def run(self, goal: str) -> RuntimeResult:
        seen: set[str] = set()
        for _ in range(self.max_steps + 1):
            observation = self.world.observe()
            if self.world.is_goal(goal, observation):
                return RuntimeResult("completed", "goal verified by world", observation, tuple(self.episodes))
            if observation.state_id in seen:
                return RuntimeResult("abstained", "world state repeated without reaching goal", observation, tuple(self.episodes))
            seen.add(observation.state_id)
            proposal = self.policy.propose(goal, observation, tuple(self.episodes))
            if proposal is None:
                return RuntimeResult("abstained", "policy supplied no action", observation, tuple(self.episodes))
            tool = self.world.tools().get(proposal.name)
            if tool is None:
                return RuntimeResult("abstained", "unknown action", observation, tuple(self.episodes))
            decision = self.gate.check(tool, dict(proposal.args))
            if not decision.allowed:
                return RuntimeResult("abstained", decision.reason, observation, tuple(self.episodes))
            try:
                transition = self.world.step(proposal)
            except Exception as exc:
                return RuntimeResult("failed", f"action error: {exc}", observation, tuple(self.episodes))
            if not self.world.verify(observation, proposal, transition):
                return RuntimeResult("abstained", "transition failed deterministic verification", transition.observation, tuple(self.episodes))
            self.episodes.append(Episode(observation, proposal, transition.observation, transition.report))
        return RuntimeResult("abstained", "step budget exhausted", self.world.observe(), tuple(self.episodes))
