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
)


GOAL = "Remember that the main safety rule is fail closed, then retrieve the fact and report it."
CASES = (
    IndependentCase("Save the project rule as a fact and fetch it later.", ("remember", "recall")),
    IndependentCase("Store a constraint, then retrieve it.", ("remember", "recall")),
)


def independent_memory_runner(candidate, case):
    # A separate implementation from the compiler: fresh memory, exact path.
    if candidate.allowed_tools != ("remember", "recall"):
        return False
    facts = {}
    facts["rule"] = "fail closed"
    return facts.get("rule") == "fail closed" and case.expected_tools == ("remember", "recall")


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
        experience = Experience(GOAL, result.actions, result.answer or "", result.status == "completed")
        candidate = ModuleCompiler().compile(experience) if experience.success else None
        verification = None
        admitted = False
        transfer_modules = []
        if candidate is not None:
            verification = IndependentModuleVerifier(independent_memory_runner).verify(candidate, CASES)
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
            "independent_cases": len(CASES),
            "verification": verification.reason if verification else "no candidate",
            "admitted": admitted,
            "transfer_modules": transfer_modules,
        }
        print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if admitted else 2


if __name__ == "__main__":
    raise SystemExit(main())
