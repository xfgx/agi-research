"""Non-authoritative model-backed planner.

The model proposes JSON only. It cannot select tools outside the executor's
allowlist, cannot grant sensitivity/approval, and cannot execute a step.
Malformed or ambiguous output becomes a rejected proposal.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from task_graph import TaskGraph, TaskGraphError, TaskStep
from tools import Tool


class TextModel(Protocol):
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str: ...


_SCHEMA = """Return exactly one JSON object with this schema. The `goal` field
must copy the requested goal byte-for-byte; do not summarize, translate, or
normalize it:
{"goal": "<exact requested goal>", "steps": [
  {"step_id": "<unique id>", "action": "<description>",
   "tool": "<allowlisted tool>", "args": {}, "depends_on": ["<step id>"]}
]}

Do not include markdown, explanations, approval fields, or unknown tools.
The plan is only a proposal and will be validated before execution."""


def _json_object(text: str) -> Any:
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
    if not candidate.startswith("{") or not candidate.endswith("}"):
        raise ValueError("planner output must be one JSON object")
    return json.loads(candidate)


@dataclass
class ModelPlanner:
    model: TextModel
    tools: Mapping[str, Tool]
    max_steps: int = 16
    last_error: str | None = field(default=None, init=False)

    def propose(self, goal: str) -> TaskGraph | None:
        self.last_error = None
        try:
            raw = self.model.generate(
                _SCHEMA + "\nAllowlisted tools: " + ", ".join(sorted(self.tools)),
                [{"role": "user", "content": goal}],
            )
            return self.parse_proposal(goal, raw)
        except (ValueError, TypeError, json.JSONDecodeError, TaskGraphError) as exc:
            self.last_error = str(exc)
            return None

    def parse_proposal(self, goal: str, raw: str) -> TaskGraph:
        """Parse a model proposal using the same strict rules as `propose`."""
        payload = _json_object(raw)
        return self._parse(goal, payload)

    def _parse(self, requested_goal: str, payload: Any) -> TaskGraph:
        if not isinstance(payload, dict):
            raise ValueError("planner payload must be an object")
        if set(payload) != {"goal", "steps"}:
            raise ValueError("planner payload has unexpected fields")
        if payload["goal"] != requested_goal:
            raise ValueError("planner goal does not match requested goal")
        raw_steps = payload["steps"]
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("planner must return a non-empty steps list")
        if len(raw_steps) > self.max_steps:
            raise ValueError("planner exceeded max_steps")

        steps: list[TaskStep] = []
        allowed_step_fields = {"step_id", "action", "tool", "args", "depends_on"}
        for raw_step in raw_steps:
            if not isinstance(raw_step, dict):
                raise ValueError("each step must be an object")
            if set(raw_step) != allowed_step_fields:
                raise ValueError("step has unexpected or missing fields")
            step_id = raw_step["step_id"]
            action = raw_step["action"]
            tool = raw_step["tool"]
            args = raw_step["args"]
            depends_on = raw_step["depends_on"]
            if (
                not isinstance(step_id, str)
                or not isinstance(action, str)
                or not isinstance(tool, str)
                or not isinstance(args, dict)
                or not isinstance(depends_on, list)
                or not all(isinstance(item, str) for item in depends_on)
            ):
                raise ValueError("invalid step field type")
            if tool not in self.tools:
                raise ValueError(f"unknown tool: {tool}")
            validator = self.tools[tool].validate_args
            if validator is not None:
                validator(args)
            # Sensitivity is sourced from the registered Tool, never from the
            # model's output. Approval is still decided by SafetyGate later.
            steps.append(
                TaskStep(
                    step_id=step_id,
                    action=action,
                    tool=tool,
                    args=args,
                    depends_on=tuple(depends_on),
                    sensitive=self.tools[tool].sensitive,
                )
            )
        return TaskGraph(requested_goal, tuple(steps))