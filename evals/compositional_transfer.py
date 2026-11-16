"""Offline composition-OOD evaluation with a local exact oracle."""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compositional_space import CompositionalSpace, key
from open_world_families import generate_families

def score(space: CompositionalSpace, family: Any) -> dict[str, int | float]:
    predictions = [space.predict(value) for value in family.holdouts]
    answers = [family.answer(value) for value in family.holdouts]
    false_accepts = sum(p.value is not None and key(p.value) != key(a) for p, a in zip(predictions, answers))
    return {"cases": len(predictions), "correct": sum(key(p.value) == key(a) for p, a in zip(predictions, answers)), "abstentions": sum(p.value is None for p in predictions), "false_accepts": false_accepts, "candidate_count": space.candidate_count}

def run(seed: int = 2026) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for family in generate_families(seed):
        passive = CompositionalSpace(family, max_depth=3)
        active = CompositionalSpace(family, max_depth=3)
        for value in family.initial:
            answer = family.answer(value)
            passive.observe(value, answer)
            active.observe(value, answer)
        probe = active.select_probe()
        if probe is None or not active.apply_probe(probe, family.answer(probe.value)):
            raise AssertionError(f"no valid probe for {family.name}")
        reports[family.name] = {"target_depth": len(family.target.ops), "initial_candidates": len(passive._all), "passive": score(passive, family), "active": score(active, family), "probe_expected_remaining": probe.expected_remaining}
    return {"seed": seed, "families": reports}

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
