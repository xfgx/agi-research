"""Inspectable conditional computation for the product-facing agent.

This is the safe, model-agnostic interpretation of "coloured neurons":
modules are named, colour-labelled capabilities that can be activated or
deactivated per goal. They are not claims about hidden transformer neurons.
Temperature controls stochastic module routing, not the provider's internal
sampling temperature.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))


@dataclass(frozen=True)
class CognitiveModule:
    name: str
    color: str
    tags: frozenset[str]
    instruction: str


@dataclass(frozen=True)
class Activation:
    modules: tuple[CognitiveModule, ...]
    temperature: float

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(module.name for module in self.modules)

    def prompt(self) -> str:
        lines = [
            f"ACTIVE_MODULES temperature={self.temperature:.3f}:",
            "Only the following capability modules are active for this goal:",
        ]
        for module in self.modules:
            lines.append(
                f"- {module.name} [{module.color}]: {module.instruction}"
            )
        lines.append(
            "Do not claim an inactive capability was used. If the active "
            "modules are insufficient, inspect available observations or abstain."
        )
        return "\n".join(lines)


DEFAULT_MODULES = (
    CognitiveModule(
        "memory",
        "blue",
        frozenset({"remember", "recall", "memory", "fact", "learn", "knowledge"}),
        "retrieve and consolidate user-approved session facts.",
    ),
    CognitiveModule(
        "workspace",
        "green",
        frozenset({"inspect", "read", "file", "project", "workspace", "repository", "code"}),
        "inspect the bounded workspace through read-only tools.",
    ),
    CognitiveModule(
        "reasoning",
        "yellow",
        frozenset({"analyze", "compare", "explain", "solve", "plan", "why", "summarize"}),
        "decompose the goal and revise the next action from observations.",
    ),
    CognitiveModule(
        "verification",
        "red",
        frozenset({"verify", "check", "evidence", "validate", "correct", "test"}),
        "separate observed facts from assumptions before finishing.",
    ),
)


class ModuleRouter:
    """Select a small active capability set with an explicit temperature.

    At temperature zero this is deterministic top-k routing. At higher
    temperatures the same scores are sampled with a seeded RNG. The router is
    deliberately outside the model so its behaviour is observable and tested.
    """

    def __init__(
        self,
        modules: tuple[CognitiveModule, ...] = DEFAULT_MODULES,
        *,
        temperature: float = 0.0,
        top_k: int = 2,
        seed: int = 0,
    ) -> None:
        if not modules:
            raise ValueError("at least one module is required")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.modules = tuple(modules)
        self.temperature = float(temperature)
        self.top_k = min(top_k, len(self.modules))
        self._rng = random.Random(seed)

    def _scores(self, goal: str) -> list[float]:
        words = _tokens(goal)
        return [
            1.0 + float(len(words & module.tags))
            for module in self.modules
        ]

    def activate(self, goal: str) -> Activation:
        scores = self._scores(goal)
        if self.temperature == 0:
            indices = sorted(
                range(len(self.modules)),
                key=lambda index: (-scores[index], index),
            )[: self.top_k]
        else:
            # Temperature affects routing entropy only; it cannot activate
            # modules outside the registered set.
            weights = [
                math.exp((score - max(scores)) / self.temperature)
                for score in scores
            ]
            available = list(range(len(self.modules)))
            indices = []
            for _ in range(self.top_k):
                total = sum(weights[index] for index in available)
                draw = self._rng.random() * total
                chosen = available[-1]
                for index in available:
                    draw -= weights[index]
                    if draw <= 0:
                        chosen = index
                        break
                indices.append(chosen)
                available.remove(chosen)
        return Activation(
            tuple(self.modules[index] for index in indices),
            self.temperature,
        )