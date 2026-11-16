from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_modules import ModuleRouter


def test_greedy_routing_is_reproducible_and_scoped() -> None:
    router = ModuleRouter(temperature=0.0, top_k=2)
    activation = router.activate("inspect the project and verify the file")
    assert activation.names == ("workspace", "verification")
    assert {module.color for module in activation.modules} == {"green", "red"}


def test_temperature_is_seeded_and_can_explore() -> None:
    first = ModuleRouter(temperature=0.8, top_k=2, seed=7).activate("remember a fact")
    second = ModuleRouter(temperature=0.8, top_k=2, seed=7).activate("remember a fact")
    assert first.names == second.names
    assert len(first.modules) == 2
    assert set(first.names) <= {"memory", "workspace", "reasoning", "verification"}


def test_invalid_temperature_fails_closed() -> None:
    try:
        ModuleRouter(temperature=-1)
    except ValueError as exc:
        assert "temperature" in str(exc)
    else:
        raise AssertionError("negative temperature was accepted")


if __name__ == "__main__":
    test_greedy_routing_is_reproducible_and_scoped()
    test_temperature_is_seeded_and_can_explore()
    test_invalid_temperature_fails_closed()
    print("PASS adaptive module tests")