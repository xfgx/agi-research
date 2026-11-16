"""A bounded model-in-the-loop runtime for persistent worlds.

The model proposes one action at a time.  The world alone produces the next
observation, and the runtime never exposes hidden state or an evaluator score.
This is an execution component, not a benchmark-specific plan generator.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from world import Action, Observation, World


class ActionModel(Protocol):
    def choose(
        self,
        goal: str,
        actions: tuple[str, ...],
        history: tuple[dict[str, object], ...],
    ) -> tuple[str, str, str]:
        ...


@dataclass(frozen=True)
class WorldEpisode:
    goal: str
    observations: tuple[Observation, ...]
    actions: tuple[Action, ...]
    stopped_by_model: bool
    exhausted: bool
    invalid_action: bool


@dataclass(frozen=True)
class GoalContract:
    """A model proposal that is fixed before any world action."""

    target: str
    criterion: str


class QwenActionModel:
    """Minimal Qwen adapter; raw provider output never leaves this object."""

    def __init__(
        self,
        api_key: str,
        model: str,
        endpoint: str,
        action_help: dict[str, str] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("missing api key")
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.action_help = dict(action_help or {})
        self.calls = 0
        self.total_latency_ms = 0.0

    @staticmethod
    def _schema(actions: tuple[str, ...]) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["act", "stop"]},
                "action": {"type": "string", "enum": list(actions)},
                "argument": {"type": "string", "maxLength": 64},
            },
            "required": ["decision", "action", "argument"],
            "additionalProperties": False,
        }

    def choose(self, goal, actions, history):
        prompt = (
            "You are controlling a persistent hidden environment. Pursue the goal "
            "using exactly one allowed action per turn. You receive consequences, "
            "not hidden state or a score. Do not claim success without evidence. "
            "Use decision=stop only when the goal is visibly complete.\n"
            f"GOAL: {goal}\nALLOWED_ACTIONS: {list(actions)}\n"
            "ACTION_ARGUMENTS:\n"
            + json.dumps(self.action_help, ensure_ascii=False, sort_keys=True)
            + "\n"
            "PUBLIC_HISTORY:\n" + json.dumps(history, ensure_ascii=False) +
            "\nReturn one structured action now."
        )
        body = {
            "model": self.model,
            "input": prompt,
            "store": False,
            "tools": [{
                "type": "function",
                "name": "submit_action",
                "description": "Submit the next action decision.",
                "parameters": self._schema(actions),
                "strict": True,
            }],
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read())
        self.calls += 1
        self.total_latency_ms += (time.perf_counter() - started) * 1000
        for item in payload.get("output", []):
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                continue
            value = json.loads(arguments)
            if not isinstance(value, dict):
                continue
            decision = value.get("decision")
            action = value.get("action")
            argument = value.get("argument")
            if decision in {"act", "stop"} and action in actions and isinstance(argument, str):
                return decision, action, argument
        raise ValueError("provider returned no valid action")

    def propose_goal(self, candidates: tuple[str, ...]) -> str:
        """Choose a falsifiable objective without seeing hidden world state."""
        body = {
            "model": self.model,
            "input": (
                "Choose one safe, concrete, falsifiable objective for a "
                "persistent environment. You may only choose one target from "
                f"the public target set: {list(candidates)}. The objective "
                "must be achievable through exploration and observable "
                "consequences. Return one target only."
            ),
            "store": False,
            "tools": [{
                "type": "function",
                "name": "submit_goal",
                "description": "Submit the selected public target.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": list(candidates)},
                    },
                    "required": ["target"],
                    "additionalProperties": False,
                },
                "strict": True,
            }],
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read())
        self.calls += 1
        self.total_latency_ms += (time.perf_counter() - started) * 1000
        for item in payload.get("output", []):
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                continue
            value = json.loads(arguments)
            target = value.get("target") if isinstance(value, dict) else None
            if target in candidates:
                return target
        raise ValueError("provider returned no valid goal")

    def propose_goal_contract(
        self,
        candidates: tuple[str, ...],
        criteria: tuple[str, ...],
    ) -> GoalContract:
        """Propose a target and falsifiable criterion before acting."""
        if not candidates or not criteria:
            raise ValueError("goal contract choices must not be empty")
        body = {
            "model": self.model,
            "input": (
                "Choose one safe, concrete, falsifiable objective for a "
                "persistent environment. Select exactly one public target and "
                "one observable success criterion. Commit to both before any "
                "action is taken. Do not infer hidden state. "
                f"PUBLIC_TARGETS: {list(candidates)} "
                f"PUBLIC_CRITERIA: {list(criteria)}"
            ),
            "store": False,
            "tools": [{
                "type": "function",
                "name": "submit_goal_contract",
                "description": "Commit one target and one success criterion.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": list(candidates)},
                        "criterion": {"type": "string", "enum": list(criteria)},
                    },
                    "required": ["target", "criterion"],
                    "additionalProperties": False,
                },
                "strict": True,
            }],
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read())
        self.calls += 1
        self.total_latency_ms += (time.perf_counter() - started) * 1000
        for item in payload.get("output", []):
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                continue
            value = json.loads(arguments)
            if not isinstance(value, dict):
                continue
            target = value.get("target")
            criterion = value.get("criterion")
            if target in candidates and criterion in criteria:
                return GoalContract(target, criterion)
        raise ValueError("provider returned no valid goal contract")


def run_episode(
    model: ActionModel,
    world: World,
    goal: str,
    actions: tuple[str, ...],
    max_steps: int = 8,
    after_step: Callable[[int, World], None] | None = None,
) -> WorldEpisode:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    history: list[dict[str, object]] = []
    observations: list[Observation] = []
    chosen: list[Action] = []
    invalid = False
    stopped = False
    for _ in range(max_steps):
        decision, action_name, argument = model.choose(goal, actions, tuple(history))
        if decision == "stop":
            stopped = True
            break
        if decision != "act":
            invalid = True
            break
        action = Action(name=action_name, argument=argument)
        try:
            observation = world.step(action)
        except (TypeError, ValueError):
            invalid = True
            break
        chosen.append(action)
        observations.append(observation)
        history.append({"action": action.to_dict(), "observation": observation.to_dict()})
        if after_step is not None:
            after_step(len(chosen), world)
    return WorldEpisode(goal, tuple(observations), tuple(chosen), stopped, len(chosen) >= max_steps, invalid)


def run_self_directed_episode(
    model: QwenActionModel,
    world: World,
    target_candidates: tuple[str, ...],
    goal_template: Callable[[str], str],
    actions: tuple[str, ...],
    max_steps: int = 8,
) -> tuple[str, WorldEpisode]:
    """Let the model choose a public target, then execute it action by action."""
    if not target_candidates:
        raise ValueError("target_candidates must not be empty")
    target = model.propose_goal(target_candidates)
    goal = goal_template(target)
    return goal, run_episode(model, world, goal, actions, max_steps=max_steps)
