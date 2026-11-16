"""Stage 24: bounded memory pressure and deliberate conflict handling."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bounded_memory import BoundedSkillMemory

def run() -> dict[str, object]:
    memory = BoundedSkillMemory(capacity=2)
    memory.add_skill("alpha", lambda value: value + 1)
    memory.add_skill("beta", lambda value: value * 2)
    memory.observe("alpha", 1, 2)
    memory.observe("beta", 2, 4)
    # Use alpha so beta is the deterministic LRU victim.
    retained = memory.predict("alpha", 10)
    memory.add_skill("gamma", lambda value: value - 1)
    evicted = memory.predict("beta", 10)
    memory.observe("gamma", 3, 2)
    before_conflict = memory.state("gamma")
    memory.observe("gamma", 3, 99)
    after_conflict = memory.predict("gamma", 3)
    return {
        "capacity": memory.capacity,
        "retained_alpha": retained.value == 11,
        "evicted_beta_reason": evicted.reason,
        "evictions": memory.evictions,
        "gamma_before_conflict": before_conflict,
        "gamma_after_conflict_state": memory.state("gamma"),
        "conflict_prediction_is_abstain": after_conflict.value is None,
        "conflicts": memory.conflicts,
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
