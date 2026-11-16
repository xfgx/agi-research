from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bounded_memory import BoundedSkillMemory

def test_lru_eviction_is_safe_abstention():
    memory = BoundedSkillMemory(capacity=2)
    memory.add_skill("a", lambda value: value + 1)
    memory.add_skill("b", lambda value: value * 2)
    memory.observe("a", 1, 2); memory.observe("b", 1, 2)
    assert memory.predict("a", 10).value == 11
    memory.add_skill("c", lambda value: value - 1)
    result = memory.predict("b", 10)
    assert result.value is None
    assert result.reason == "skill evicted or unknown"
    assert memory.state("a") == "verified"

def test_conflict_quarantines_instead_of_last_write_wins():
    memory = BoundedSkillMemory(capacity=1)
    memory.add_skill("x", lambda value: value)
    memory.observe("x", "same", "good")
    memory.observe("x", "same", "bad")
    assert memory.state("x") == "conflicted"
    assert memory.predict("x", "same").value is None
