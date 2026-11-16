#!/usr/bin/env python3
"""Bounded live demonstration of experience -> candidate -> held-out admission.

The live model supplies only the experience. Candidate validation and the
independent verifier are local and deterministic; no raw model output is
persisted or printed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_modules import DEFAULT_MODULES, ModuleRouter
from agent_service import AutonomousAgent, JsonSessionStore
from run_agent import AdaptionTextModel
from self_generated_modules import (
    Experience,
    IndependentCase,
    IndependentModuleVerifier,
    ModuleCompiler,
    ModuleLibrary,
    OperationContract,
    topological_steps,
)


GOAL = (
    "Build a branched composition over 3,1,2: first sort the sequence, "
    "then create a unique branch and a reverse branch from that same sorted "
    "result, and finally merge the two branch results. Use __step_id and "
    "__depends_on metadata so the graph records the fork and join."
)
CASES = (
    IndependentCase(
        "Branch from a sorted pipe sequence 3|1|2|1: unique and reverse, then merge.",
        ("sort_numbers", "unique_numbers", "reverse_numbers", "merge_numbers"),
        "3|1|2|1",
        "1|2|3|3|2|1|1",
        "pipe",
    ),
    IndependentCase(
        "Branch from JSON [5,2,5,1]: unique and reverse, then merge.",
        ("sort_numbers", "unique_numbers", "reverse_numbers", "merge_numbers"),
        "[5,2,5,1]",
        "[1,2,5,5,5,2,1]",
        "json",
    ),
    IndependentCase(
        "Branch from whitespace 4 3 4 1: unique and reverse, then merge.",
        ("sort_numbers", "unique_numbers", "reverse_numbers", "merge_numbers"),
        "4 3 4 1",
        "1 3 4 4 4 3 1",
        "space",
    ),
)


def independent_representation_runner(candidate, case):
    # A separate implementation from the compiler: distinct parser/renderer
    # paths and a separate operation oracle.
    if len(candidate.composition) < 2:
        return False
    if not any(len(step.depends_on) >= 2 for step in candidate.composition):
        return False
    if not any(len(step.depends_on) == 1 for step in candidate.composition):
        return False
    if case.representation == "pipe":
        values = [int(value) for value in case.input_value.split("|")]
    elif case.representation == "json":
        values = json.loads(case.input_value)
    elif case.representation == "space":
        values = [int(value) for value in case.input_value.split()]
    else:
        return False
    if not isinstance(values, list) or not all(isinstance(value, int) for value in values):
        return False
    operation_registry = {
        "sort_sequence": lambda inputs: sorted(inputs[0]) if len(inputs) == 1 else None,
        "unique_sequence": lambda inputs: list(dict.fromkeys(inputs[0])) if len(inputs) == 1 else None,
        "reverse_sequence": lambda inputs: list(reversed(inputs[0])) if len(inputs) == 1 else None,
        "merge_sequences": lambda inputs: [
            item for sequence in inputs for item in sequence
        ],
    }
    outputs = {}
    for step in topological_steps(candidate.composition):
        inputs = (
            [outputs[parent] for parent in step.depends_on]
            if step.depends_on
            else [values]
        )
        operation = operation_registry.get(step.operation_id)
        if operation is None:
            return False
        output = operation(inputs)
        if output is None:
            return False
        outputs[step.step_id] = output
    if not outputs:
        return False
    values = outputs[topological_steps(candidate.composition)[-1].step_id]
    if case.representation == "pipe":
        output = "|".join(str(value) for value in values)
    elif case.representation == "json":
        output = json.dumps(values, separators=(",", ":"))
    else:
        output = " ".join(str(value) for value in values)
    return output == case.expected_output


def main() -> int:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    model_name = os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")
    with tempfile.TemporaryDirectory() as directory:
        agent = AutonomousAgent(
            AdaptionTextModel(key, model_name),
            JsonSessionStore(Path(directory) / "session.json"),
            "live-self-generation",
            ROOT,
            max_steps=5,
            router=ModuleRouter(temperature=0.0, seed=11),
        )
        result = agent.run(GOAL)
        operation_contracts = tuple(
            OperationContract(
                agent.tools[action].operation_id or "",
                agent.tools[action].input_type or "unknown",
                agent.tools[action].output_type or "unknown",
                frozenset(agent.tools[action].semantic_tags),
            )
            for action in result.actions
        )
        experience = Experience(
            GOAL,
            result.actions,
            result.answer or "",
            result.status == "completed",
            operation_contracts,
            result.operation_dependencies,
        )
        candidate = ModuleCompiler().compile(experience) if experience.success else None
        verification = None
        admitted = False
        transfer_modules = []
        if candidate is not None:
            verification = IndependentModuleVerifier(
                independent_representation_runner
            ).verify(candidate, CASES)
            library = ModuleLibrary()
            admitted = library.verify_and_admit(candidate, verification)
            if admitted:
                router = ModuleRouter(
                    modules=DEFAULT_MODULES + library.active_modules(),
                    temperature=0.0,
                    top_k=2,
                    seed=11,
                )
                transfer_modules = list(router.activate(CASES[0].goal).names)
        output = {
            "model": model_name,
            "live_status": result.status,
            "live_actions": list(result.actions),
            "candidate_created": candidate is not None,
            "candidate_name": candidate.name if candidate else None,
            "candidate_color": candidate.color if candidate else None,
            "candidate_tool_scope": list(candidate.allowed_tools) if candidate else [],
            "abstract_operations": list(candidate.abstract_operations) if candidate else [],
            "independent_cases": len(CASES),
            "representations": list(verification.representations) if verification else [],
            "composition": list(candidate.abstract_operations) if candidate else [],
            "operation_dependencies": [list(item) for item in result.operation_dependencies],
            "verification": verification.reason if verification else "no candidate",
            "admitted": admitted,
            "transfer_modules": transfer_modules,
        }
        print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if admitted else 2


if __name__ == "__main__":
    raise SystemExit(main())
