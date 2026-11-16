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
)


GOAL = "Sort the comma-separated numbers 3,1,2 and then reverse the resulting sequence."
CASES = (
    IndependentCase(
        "Sort the pipe-delimited values 9|2|7 and then reverse the sequence.",
        ("sort_numbers", "reverse_numbers"),
        "9|2|7",
        "9|7|2",
    ),
    IndependentCase(
        "Order the pipe-delimited sequence 4|1|3 and then reverse it.",
        ("sort_numbers", "reverse_numbers"),
        "4|1|3",
        "4|3|1",
    ),
)


def independent_pipe_runner(candidate, case):
    # A separate implementation from the compiler: independent parser/renderer.
    if candidate.abstract_operations != ("sort_sequence", "reverse_sequence"):
        return False
    values = [int(value) for value in case.input_value.split("|")]
    for operation in candidate.abstract_operations:
        if operation == "sort_sequence":
            values = sorted(values)
        elif operation == "reverse_sequence":
            values = list(reversed(values))
        else:
            return False
    output = "|".join(str(value) for value in values)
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
        )
        candidate = ModuleCompiler().compile(experience) if experience.success else None
        verification = None
        admitted = False
        transfer_modules = []
        if candidate is not None:
            verification = IndependentModuleVerifier(independent_pipe_runner).verify(candidate, CASES)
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
            "verification": verification.reason if verification else "no candidate",
            "admitted": admitted,
            "transfer_modules": transfer_modules,
        }
        print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if admitted else 2


if __name__ == "__main__":
    raise SystemExit(main())
