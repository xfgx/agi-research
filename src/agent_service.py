"""A user-facing autonomous agent session.

This module is deliberately not a benchmark runner. It is the product-facing
loop: a user gives a goal, a model chooses from registered capabilities, the
runtime executes only allowlisted actions, and the session persists useful
state without persisting raw model generations.
"""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from safety import SafetyGate
from tools import Tool
from adaptive_modules import ModuleRouter
from self_generated_modules import (
    Experience,
    ModuleCompiler,
    ModuleLibrary,
    OperationContract,
)


class TextModel(Protocol):
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str: ...


_ACTION = re.compile(r"^ACTION:\s*([a-zA-Z0-9_]+)\s*(\{.*\})?\s*$", re.DOTALL)
_FINAL = re.compile(r"^FINAL:\s*(.*)$", re.DOTALL)


@dataclass
class SessionState:
    session_id: str
    facts: dict[str, str] = field(default_factory=dict)
    events: list[dict[str, str]] = field(default_factory=list)

    def public_context(self, limit: int = 12) -> list[dict[str, str]]:
        return [dict(item) for item in self.events[-limit:]]


class JsonSessionStore:
    """Crash-safe, local-only session persistence; no model generations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self, session_id: str) -> SessionState:
        if not self.path.exists():
            return SessionState(session_id)
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("session_id") != session_id:
                return SessionState(session_id)
            facts = payload.get("facts", {})
            events = payload.get("events", [])
            if not isinstance(facts, dict) or not isinstance(events, list):
                return SessionState(session_id)
            clean_events = [
                {"kind": str(x.get("kind", "")), "text": str(x.get("text", ""))}
                for x in events
                if isinstance(x, dict)
            ]
            return SessionState(session_id, {str(k): str(v) for k, v in facts.items()}, clean_events)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return SessionState(session_id)

    def save(self, state: SessionState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"session_id": state.session_id, "facts": state.facts, "events": state.events[-200:]}
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            temporary = Path(handle.name)
        temporary.replace(self.path)


def _exact(args: dict, fields: dict[str, int]) -> None:
    if not isinstance(args, dict) or set(args) != set(fields):
        raise ValueError(f"arguments must contain exactly: {sorted(fields)}")
    for key, max_length in fields.items():
        value = args[key]
        if not isinstance(value, str) or not value.strip() or len(value) > max_length:
            raise ValueError(f"{key} must be a non-empty string <= {max_length} chars")


def _session_tools(state: SessionState, workspace: Path) -> dict[str, Tool]:
    workspace = workspace.resolve()

    def remember(args: dict) -> str:
        _exact(args, {"key": 128, "value": 2000})
        key, value = args["key"].strip().lower(), args["value"].strip()
        state.facts[key] = value
        state.events.append({"kind": "memory", "text": f"remembered {key}"})
        return f"remembered: {key}"

    def recall(args: dict) -> str:
        _exact(args, {"key": 128})
        key = args["key"].strip().lower()
        value = state.facts.get(key)
        return value if value is not None else "unknown"

    def list_workspace(args: dict) -> str:
        _exact(args, {"path": 256})
        target = (workspace / args["path"]).resolve()
        if target != workspace and workspace not in target.parents:
            raise ValueError("path escapes workspace")
        if not target.is_dir():
            raise ValueError("path is not a directory")
        names = sorted(item.name for item in target.iterdir())[:200]
        return "\n".join(names) if names else "(empty)"

    def read_file(args: dict) -> str:
        _exact(args, {"path": 256})
        target = (workspace / args["path"]).resolve()
        if target != workspace and workspace not in target.parents:
            raise ValueError("path escapes workspace")
        if not target.is_file():
            raise ValueError("path is not a file")
        return target.read_text(encoding="utf-8", errors="replace")[:12000]

    def sort_numbers(args: dict) -> str:
        _exact(args, {"values": 512})
        raw_values = [part.strip() for part in args["values"].split(",")]
        if not raw_values or any(
            not re.fullmatch(r"-?\d+", item) for item in raw_values
        ):
            raise ValueError("values must be comma-separated integers")
        return ",".join(str(value) for value in sorted(int(item) for item in raw_values))

    def reverse_numbers(args: dict) -> str:
        _exact(args, {"values": 512})
        raw_values = [part.strip() for part in args["values"].split(",")]
        if not raw_values or any(
            not re.fullmatch(r"-?\d+", item) for item in raw_values
        ):
            raise ValueError("values must be comma-separated integers")
        return ",".join(raw_values[::-1])

    def unique_numbers(args: dict) -> str:
        _exact(args, {"values": 512})
        raw_values = [part.strip() for part in args["values"].split(",")]
        if not raw_values or any(
            not re.fullmatch(r"-?\d+", item) for item in raw_values
        ):
            raise ValueError("values must be comma-separated integers")
        seen: set[int] = set()
        unique: list[int] = []
        for item in raw_values:
            value = int(item)
            if value not in seen:
                seen.add(value)
                unique.append(value)
        return ",".join(str(value) for value in unique)

    def merge_numbers(args: dict) -> str:
        _exact(args, {"left": 512, "right": 512})
        values: list[str] = []
        for key in ("left", "right"):
            parts = [part.strip() for part in args[key].split(",")]
            if not parts or any(not re.fullmatch(r"-?\d+", item) for item in parts):
                raise ValueError(f"{key} must contain comma-separated integers")
            values.extend(parts)
        return ",".join(values)

    return {
        "remember": Tool("remember", 'Persist a fact. Args: {"key":"...","value":"..."}', remember, validate_args=lambda a: _exact(a, {"key": 128, "value": 2000}), verify_output=lambda x: x.startswith("remembered:")),
        "recall": Tool("recall", 'Retrieve a fact. Args: {"key":"..."}', recall, validate_args=lambda a: _exact(a, {"key": 128}), verify_output=lambda x: x != "unknown"),
        "list_workspace": Tool("list_workspace", 'List files. Args: {"path":"."}', list_workspace, validate_args=lambda a: _exact(a, {"path": 256})),
        "read_file": Tool("read_file", 'Read a UTF-8 text file. Args: {"path":"relative/path"}', read_file, validate_args=lambda a: _exact(a, {"path": 256})),
        "sort_numbers": Tool(
            "sort_numbers",
            'Sort comma-separated integers. Args: {"values":"3,1,2"}',
            sort_numbers,
            validate_args=lambda a: _exact(a, {"values": 512}),
            verify_output=lambda x: bool(re.fullmatch(r"-?\d+(,-?\d+)*", x)),
            operation_id="sort_sequence",
            input_type="delimited_integer_sequence",
            output_type="delimited_integer_sequence",
            semantic_tags=("sort", "order", "ascending", "sequence"),
        ),
        "reverse_numbers": Tool(
            "reverse_numbers",
            'Reverse comma-separated integers. Args: {"values":"1,2,3"}',
            reverse_numbers,
            validate_args=lambda a: _exact(a, {"values": 512}),
            verify_output=lambda x: bool(re.fullmatch(r"-?\d+(,-?\d+)*", x)),
            operation_id="reverse_sequence",
            input_type="delimited_integer_sequence",
            output_type="delimited_integer_sequence",
            semantic_tags=("reverse", "sequence"),
        ),
        "unique_numbers": Tool(
            "unique_numbers",
            'Remove duplicate comma-separated integers. Args: {"values":"1,1,2"}',
            unique_numbers,
            validate_args=lambda a: _exact(a, {"values": 512}),
            verify_output=lambda x: bool(re.fullmatch(r"-?\d+(,-?\d+)*", x)),
            operation_id="unique_sequence",
            input_type="delimited_integer_sequence",
            output_type="delimited_integer_sequence",
            semantic_tags=("unique", "deduplicate", "sequence"),
        ),
        "merge_numbers": Tool(
            "merge_numbers",
            'Merge two comma-separated integer sequences. Args: {"left":"1,2","right":"3,4"}',
            merge_numbers,
            validate_args=lambda a: _exact(a, {"left": 512, "right": 512}),
            verify_output=lambda x: bool(re.fullmatch(r"-?\d+(,-?\d+)*", x)),
            operation_id="merge_sequences",
            input_type="delimited_integer_sequence",
            output_type="delimited_integer_sequence",
            semantic_tags=("merge", "combine", "sequence"),
        ),
    }


@dataclass(frozen=True)
class ServiceResult:
    status: str
    answer: str | None
    actions: tuple[str, ...]
    reason: str
    active_modules: tuple[str, ...] = ()
    routing_temperature: float = 0.0
    generated_candidate: str | None = None
    operation_dependencies: tuple[tuple[int, ...], ...] = ()


class AutonomousAgent:
    """Long-lived general-purpose session around a model policy."""

    def __init__(self, model: TextModel, store: JsonSessionStore, session_id: str, workspace: str | Path = ".", gate: SafetyGate | None = None, max_steps: int = 12, router: ModuleRouter | None = None, module_library: ModuleLibrary | None = None, module_compiler: ModuleCompiler | None = None) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.model = model
        self.store = store
        self.state = store.load(session_id)
        self.tools = _session_tools(self.state, Path(workspace))
        self.gate = gate or SafetyGate()
        self.max_steps = max_steps
        self.router = router or ModuleRouter()
        self.module_library = module_library
        self.module_compiler = module_compiler or ModuleCompiler()

    def _generate_candidate(
        self,
        goal: str,
        actions: list[str],
        answer: str,
        operation_contracts: list[OperationContract],
        operation_dependencies: list[tuple[int, ...]],
    ) -> str | None:
        if self.module_library is None or not actions:
            return None
        if (
            len(actions) != len(operation_contracts)
            or len(actions) != len(operation_dependencies)
        ):
            return None
        try:
            candidate = self.module_compiler.compile(
                Experience(
                    goal,
                    tuple(actions),
                    answer,
                    True,
                    tuple(operation_contracts),
                    tuple(operation_dependencies),
                )
            )
        except ValueError:
            return None
        self.module_library.add_candidate(candidate)
        return candidate.name

    def _instructions(self, activation) -> str:
        tools = "\n".join(f"- {tool.name}: {tool.description}" for tool in self.tools.values())
        return (
            "You are an autonomous general-purpose assistant. Pursue the user's goal "
            "using available tools, inspect observations, and revise your approach when "
            "needed. Never claim an action happened unless its observation confirms it. "
            "On every turn emit exactly one line in one of these forms:\n"
            "ACTION: <tool> <JSON object>\nFINAL: <answer>\n"
            "For a declarative composition, an ACTION JSON may also include "
            "reserved metadata fields __step_id (string) and __depends_on "
            "(list of earlier step IDs). The executor removes these metadata "
            "fields before validating tool arguments.\n"
            "Available tools:\n" + tools + "\n\n" + activation.prompt()
        )

    def run(self, goal: str) -> ServiceResult:
        if not goal.strip():
            return ServiceResult("abstained", None, (), "empty goal")
        activation = self.router.activate(goal)
        messages = [{"role": "user", "content": goal}]
        for event in self.state.public_context():
            messages.append({"role": "user", "content": f"SESSION_EVENT: {event['text']}"})
        actions: list[str] = []
        operation_contracts: list[OperationContract] = []
        step_ids: list[str] = []
        operation_dependencies: list[tuple[int, ...]] = []
        for _ in range(self.max_steps):
            raw = self.model.generate(self._instructions(activation), messages).strip()
            final = _FINAL.fullmatch(raw)
            if final:
                answer = final.group(1).strip()
                candidate_name = self._generate_candidate(
                    goal,
                    actions,
                    answer,
                    operation_contracts,
                    operation_dependencies,
                )
                self.state.events.append({"kind": "final", "text": answer[:2000]})
                self.store.save(self.state)
                return ServiceResult(
                    "completed",
                    answer,
                    tuple(actions),
                    "model finished",
                    activation.names,
                    activation.temperature,
                    candidate_name,
                    tuple(operation_dependencies),
                )
            match = _ACTION.fullmatch(raw)
            if not match:
                self.state.events.append({"kind": "error", "text": "invalid model action"})
                self.store.save(self.state)
                return ServiceResult("abstained", None, tuple(actions), "invalid model protocol", activation.names, activation.temperature)
            name = match.group(1)
            try:
                args = json.loads(match.group(2) or "{}")
            except json.JSONDecodeError:
                args = None
            step_id = f"step_{len(actions)}"
            dependency_ids = [step_ids[-1]] if step_ids else []
            if isinstance(args, dict):
                raw_step_id = args.pop("__step_id", step_id)
                raw_dependencies = args.pop("__depends_on", dependency_ids)
                if (
                    not isinstance(raw_step_id, str)
                    or not raw_step_id.strip()
                    or raw_step_id in step_ids
                    or not isinstance(raw_dependencies, list)
                    or not all(isinstance(item, str) for item in raw_dependencies)
                    or any(item not in step_ids for item in raw_dependencies)
                ):
                    self.state.events.append(
                        {"kind": "error", "text": "invalid composition metadata"}
                    )
                    self.store.save(self.state)
                    return ServiceResult(
                        "abstained",
                        None,
                        tuple(actions),
                        "invalid composition metadata",
                        activation.names,
                        activation.temperature,
                    )
                step_id = raw_step_id
                dependency_ids = raw_dependencies
            dependency_indices = tuple(step_ids.index(item) for item in dependency_ids)
            tool = self.tools.get(name)
            if tool is None or not isinstance(args, dict):
                observation = "denied: unknown tool or invalid arguments"
            else:
                try:
                    if tool.validate_args is not None:
                        tool.validate_args(args)
                    decision = self.gate.check(tool, args)
                    if not decision.allowed:
                        observation = f"denied: {decision.reason}"
                    else:
                        observation = tool.run(args)
                        if tool.verify_output is not None and not tool.verify_output(observation):
                            observation = "error: tool output failed verification"
                except (TypeError, ValueError, OSError) as exc:
                    observation = f"error: {exc}"
            actions.append(name)
            step_ids.append(step_id)
            operation_dependencies.append(dependency_indices)
            if tool is not None and tool.operation_id is not None:
                operation_contracts.append(
                    OperationContract(
                        tool.operation_id,
                        tool.input_type or "unknown",
                        tool.output_type or "unknown",
                        frozenset(tool.semantic_tags),
                    )
                )
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"OBSERVATION: {observation}"},
            ])
            self.state.events.append({"kind": "action", "text": f"{name}: {observation[:500]}"})
            self.store.save(self.state)
        return ServiceResult("abstained", None, tuple(actions), "step budget exhausted", activation.names, activation.temperature)
