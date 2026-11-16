"""Safe self-generated skills from verified agent experience.

The compiler creates declarative capability modules, never executable code.
Admission requires independent cases and a separate verifier callback. A model
may provide the experience, but it cannot directly install a new tool or
permission.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from adaptive_modules import CognitiveModule, ModuleRouter


_STOP = {
    "a", "an", "and", "the", "to", "of", "in", "on", "then", "it",
    "that", "this", "is", "my", "with", "for", "please",
}
_COLORS = ("violet", "orange", "cyan", "magenta")


def _words(text: str) -> set[str]:
    return {
        word for word in re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if word not in _STOP and len(word) > 2
    }


def _concepts(text: str, actions: Iterable[str] = ()) -> set[str]:
    words = _words(text)
    action_set = set(actions)
    concepts: set[str] = set()
    if action_set & {"remember", "recall"} or words & {
        "remember", "retrieve", "recall", "store", "save", "fetch", "fact",
    }:
        concepts.add("memory")
    if action_set & {"list_workspace", "read_file"} or words & {
        "inspect", "project", "workspace", "repository", "file", "read",
    }:
        concepts.add("workspace")
    if words & {"verify", "check", "evidence", "validate", "test"}:
        concepts.add("verification")
    return concepts


@dataclass(frozen=True)
class Experience:
    goal: str
    actions: tuple[str, ...]
    outcome: str
    success: bool
    operation_contracts: tuple["OperationContract", ...] = ()
    operation_dependencies: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class OperationContract:
    """Runtime-owned type information observed during an episode.

    The compiler treats operation IDs as opaque symbols.  It never contains a
    per-tool mapping such as ``sort_numbers -> sort_sequence``.  A verifier
    may interpret the symbols independently when it evaluates transfer.
    """

    operation_id: str
    input_type: str
    output_type: str
    semantic_tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CompositionStep:
    """An anonymous declarative step in a generated composition."""

    step_id: str
    operation_id: str
    input_type: str
    output_type: str
    depends_on: tuple[str, ...] = ()


def topological_steps(
    composition: tuple[CompositionStep, ...],
) -> tuple[CompositionStep, ...]:
    """Return a deterministic topological order or reject a malformed DAG."""

    by_id = {step.step_id: step for step in composition}
    if len(by_id) != len(composition):
        raise ValueError("composition has duplicate step IDs")
    for step in composition:
        if step.step_id in step.depends_on:
            raise ValueError("composition has a self dependency")
        if not set(step.depends_on) <= set(by_id):
            raise ValueError("composition references an unknown step")
    remaining = {step.step_id for step in composition}
    ordered: list[CompositionStep] = []
    while remaining:
        ready = sorted(
            step_id
            for step_id in remaining
            if set(by_id[step_id].depends_on) <= {
                step.step_id for step in ordered
            }
        )
        if not ready:
            raise ValueError("composition contains a cycle")
        for step_id in ready:
            ordered.append(by_id[step_id])
            remaining.remove(step_id)
    return tuple(ordered)


@dataclass(frozen=True)
class GeneratedModule:
    name: str
    color: str
    tags: frozenset[str]
    instruction: str
    allowed_tools: tuple[str, ...]
    source_goal: str
    source_actions: tuple[str, ...]
    abstract_operations: tuple[str, ...] = ()
    operation_contracts: tuple[OperationContract, ...] = ()
    composition: tuple[CompositionStep, ...] = ()

    def as_cognitive_module(self) -> CognitiveModule:
        return CognitiveModule(
            self.name,
            self.color,
            self.tags,
            self.instruction,
        )


@dataclass(frozen=True)
class IndependentCase:
    goal: str
    expected_tools: tuple[str, ...]
    input_value: str = ""
    expected_output: str = ""
    representation: str = "text"


@dataclass(frozen=True)
class Verification:
    passed: bool
    checked: int
    reason: str
    representations: tuple[str, ...] = ()


class ModuleCompiler:
    """Compile a verified episode into a declarative, non-authoritative skill."""

    def compile(self, experience: Experience) -> GeneratedModule:
        if not experience.success:
            raise ValueError("only successful experience may produce a candidate")
        if not experience.goal.strip() or not experience.actions:
            raise ValueError("experience must contain a goal and actions")
        if any(not re.fullmatch(r"[a-zA-Z0-9_]+", action) for action in experience.actions):
            raise ValueError("experience contains malformed action names")
        digest = hashlib.sha256(
            (
                experience.goal
                + "\0"
                + ",".join(experience.actions)
                + "\0"
                + repr(experience.operation_dependencies)
            ).encode()
        ).hexdigest()[:10]
        concepts = _concepts(experience.goal, experience.actions)
        tags = frozenset(_words(experience.goal) | concepts | set(experience.actions))
        if not tags:
            raise ValueError("experience produced no routing tags")
        color = _COLORS[int(digest[:2], 16) % len(_COLORS)]
        sequence = " → ".join(experience.actions)
        contracts = experience.operation_contracts
        if contracts and len(contracts) != len(experience.actions):
            raise ValueError("one operation contract is required per action")
        if experience.operation_dependencies and len(experience.operation_dependencies) != len(contracts):
            raise ValueError("one dependency set is required per operation")
        dependencies = experience.operation_dependencies
        if contracts and not dependencies:
            dependencies = tuple(
                (index - 1,) if index else ()
                for index in range(len(contracts))
            )
        if any(
            any(parent < 0 or parent >= len(contracts) or parent == index for parent in parents)
            for index, parents in enumerate(dependencies)
        ):
            raise ValueError("operation dependencies contain an invalid index")
        if any(
            not contract.operation_id
            or not re.fullmatch(r"[a-zA-Z0-9_.:-]+", contract.operation_id)
            or not contract.input_type
            or not contract.output_type
            for contract in contracts
        ):
            raise ValueError("experience contains malformed operation contracts")
        for index, contract in enumerate(contracts):
            for parent in dependencies[index]:
                if contracts[parent].output_type != contract.input_type:
                    raise ValueError("operation contracts are not composable")
        # This is deliberately generic: the compiler records the opaque
        # operation sequence supplied by the registered tools.  It does not
        # know the meaning of any particular operation ID.
        composition = tuple(
            CompositionStep(
                step_id=f"step_{index}",
                operation_id=contract.operation_id,
                input_type=contract.input_type,
                output_type=contract.output_type,
                depends_on=tuple(f"step_{parent}" for parent in dependencies[index]),
            )
            for index, contract in enumerate(contracts)
        )
        topological_steps(composition)
        abstract_operations = tuple(step.operation_id for step in composition)
        for contract in contracts:
            tags = frozenset(set(tags) | set(contract.semantic_tags))
        return GeneratedModule(
            name=f"skill_{digest}",
            color=color,
            tags=tags,
            instruction=(
                f"Reuse the verified procedure {sequence} only when the goal "
                "matches this module's concepts; inspect every observation and "
                "do not invent a successful outcome."
            ),
            allowed_tools=tuple(dict.fromkeys(experience.actions)),
            source_goal=experience.goal[:2000],
            source_actions=experience.actions,
            abstract_operations=abstract_operations,
            operation_contracts=contracts,
            composition=composition,
        )


class IndependentModuleVerifier:
    """Verify routing and tool scope on held-out cases.

    `runner` must be independently implemented from the model and return true
    only when the case's expected procedure succeeds. This avoids treating
    self-consistent prompt text as evidence.
    """

    def __init__(self, runner: Callable[[GeneratedModule, IndependentCase], bool]):
        self.runner = runner

    def verify(
        self,
        candidate: GeneratedModule,
        cases: tuple[IndependentCase, ...],
    ) -> Verification:
        if not cases:
            return Verification(False, 0, "no independent cases")
        if candidate.composition:
            try:
                topological_steps(candidate.composition)
            except ValueError as exc:
                return Verification(False, 0, str(exc))
        router = ModuleRouter(
            modules=(
                CognitiveModule(
                    "base_reasoning",
                    "gray",
                    frozenset({"generic"}),
                    "reason about the goal.",
                ),
                candidate.as_cognitive_module(),
            ),
            temperature=0.0,
            top_k=1,
        )
        for case in cases:
            if not set(case.expected_tools) <= set(candidate.allowed_tools):
                return Verification(False, 0, "candidate lacks expected tool scope")
            activation = router.activate(case.goal)
            if candidate.name not in activation.names:
                return Verification(False, 0, "candidate did not transfer to held-out goal")
            if not self.runner(candidate, case):
                return Verification(False, 0, "independent case failed")
        return Verification(
            True,
            len(cases),
            "all independent cases passed",
            tuple(dict.fromkeys(case.representation for case in cases)),
        )


class ModuleLibrary:
    """Pending candidates are not active; only independently verified modules are."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.pending: dict[str, GeneratedModule] = {}
        self.verified: dict[str, GeneratedModule] = {}
        self.quarantined: dict[str, str] = {}
        self._load()

    @staticmethod
    def _encode(candidate: GeneratedModule) -> dict[str, object]:
        return {
            "name": candidate.name,
            "color": candidate.color,
            "tags": sorted(candidate.tags),
            "instruction": candidate.instruction,
            "allowed_tools": list(candidate.allowed_tools),
            "source_goal": candidate.source_goal,
            "source_actions": list(candidate.source_actions),
            "abstract_operations": list(candidate.abstract_operations),
            "operation_contracts": [
                {
                    "operation_id": contract.operation_id,
                    "input_type": contract.input_type,
                    "output_type": contract.output_type,
                    "semantic_tags": sorted(contract.semantic_tags),
                }
                for contract in candidate.operation_contracts
            ],
            "composition": [
                {
                    "step_id": step.step_id,
                    "operation_id": step.operation_id,
                    "input_type": step.input_type,
                    "output_type": step.output_type,
                    "depends_on": list(step.depends_on),
                }
                for step in candidate.composition
            ],
        }

    @staticmethod
    def _decode(payload: object) -> GeneratedModule:
        if not isinstance(payload, dict):
            raise ValueError("module must be an object")
        required = {
            "name", "color", "tags", "instruction", "allowed_tools",
            "source_goal", "source_actions", "abstract_operations",
        }
        if not required <= set(payload) or set(payload) - (
            required | {"operation_contracts", "composition"}
        ):
            raise ValueError("module has unexpected fields")
        string_fields = {"name", "color", "instruction", "source_goal"}
        list_fields = {"tags", "allowed_tools", "source_actions", "abstract_operations"}
        if any(not isinstance(payload[key], str) for key in string_fields):
            raise ValueError("module has invalid string fields")
        if any(
            not isinstance(payload[key], list)
            or not all(isinstance(item, str) for item in payload[key])
            for key in list_fields
        ):
            raise ValueError("module has invalid field types")
        # Stage 33–34 files had no operation_contracts field.  Treating the
        # field as optional preserves already-admitted declarative skills
        # instead of clearing the entire library on upgrade.
        raw_contracts = payload.get("operation_contracts", [])
        if not isinstance(raw_contracts, list):
            raise ValueError("module has invalid operation contracts")
        contracts: list[OperationContract] = []
        for raw_contract in raw_contracts:
            if not isinstance(raw_contract, dict) or set(raw_contract) != {
                "operation_id", "input_type", "output_type", "semantic_tags"
            }:
                raise ValueError("module has malformed operation contract")
            if (
                not isinstance(raw_contract["operation_id"], str)
                or not isinstance(raw_contract["input_type"], str)
                or not isinstance(raw_contract["output_type"], str)
                or not isinstance(raw_contract["semantic_tags"], list)
                or not all(isinstance(item, str) for item in raw_contract["semantic_tags"])
            ):
                raise ValueError("module has invalid operation contract fields")
            contracts.append(
                OperationContract(
                    raw_contract["operation_id"],
                    raw_contract["input_type"],
                    raw_contract["output_type"],
                    frozenset(raw_contract["semantic_tags"]),
                )
            )
        raw_composition = payload.get("composition", [])
        if not isinstance(raw_composition, list):
            raise ValueError("module has invalid composition")
        composition: list[CompositionStep] = []
        for raw_step in raw_composition:
            if not isinstance(raw_step, dict) or set(raw_step) != {
                "step_id", "operation_id", "input_type", "output_type", "depends_on"
            }:
                raise ValueError("module has malformed composition step")
            if (
                not isinstance(raw_step["step_id"], str)
                or not isinstance(raw_step["operation_id"], str)
                or not isinstance(raw_step["input_type"], str)
                or not isinstance(raw_step["output_type"], str)
                or not isinstance(raw_step["depends_on"], list)
                or not all(isinstance(item, str) for item in raw_step["depends_on"])
            ):
                raise ValueError("module has invalid composition step fields")
            composition.append(
                CompositionStep(
                    raw_step["step_id"],
                    raw_step["operation_id"],
                    raw_step["input_type"],
                    raw_step["output_type"],
                    tuple(raw_step["depends_on"]),
                )
            )
        if not composition and contracts:
            composition = [
                CompositionStep(
                    f"step_{index}",
                    contract.operation_id,
                    contract.input_type,
                    contract.output_type,
                    (f"step_{index - 1}",) if index else (),
                )
                for index, contract in enumerate(contracts)
            ]
        if composition:
            topological_steps(tuple(composition))
        return GeneratedModule(
            str(payload["name"]),
            str(payload["color"]),
            frozenset(str(item) for item in payload["tags"]),
            str(payload["instruction"]),
            tuple(str(item) for item in payload["allowed_tools"]),
            str(payload["source_goal"]),
            tuple(str(item) for item in payload["source_actions"]),
            tuple(str(item) for item in payload["abstract_operations"]),
            tuple(contracts),
            tuple(composition),
        )

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            for key, destination in (
                ("pending", self.pending),
                ("verified", self.verified),
            ):
                for raw in payload.get(key, []):
                    candidate = self._decode(raw)
                    destination[candidate.name] = candidate
            self.quarantined = {
                str(key): str(value)
                for key, value in payload.get("quarantined", {}).items()
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            self.pending.clear()
            self.verified.clear()
            self.quarantined.clear()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pending": [self._encode(item) for item in self.pending.values()],
            "verified": [self._encode(item) for item in self.verified.values()],
            "quarantined": self.quarantined,
        }
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            temporary = Path(handle.name)
        temporary.replace(self.path)

    def add_candidate(self, candidate: GeneratedModule) -> None:
        if candidate.name in self.verified:
            return
        existing = self.pending.get(candidate.name)
        if existing is not None and existing != candidate:
            self.quarantined[candidate.name] = "conflicting candidate"
            self._save()
            return
        self.pending[candidate.name] = candidate
        self._save()

    def verify_and_admit(
        self,
        candidate: GeneratedModule,
        verification: Verification,
    ) -> bool:
        self.add_candidate(candidate)
        if not verification.passed:
            self.quarantined[candidate.name] = verification.reason
            self.pending.pop(candidate.name, None)
            self._save()
            return False
        self.pending.pop(candidate.name, None)
        self.verified[candidate.name] = candidate
        self._save()
        return True

    def active_modules(self) -> tuple[CognitiveModule, ...]:
        return tuple(
            candidate.as_cognitive_module()
            for candidate in self.verified.values()
        )