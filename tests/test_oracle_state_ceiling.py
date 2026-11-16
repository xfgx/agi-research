from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from oracle_state_ceiling import collect_audited, run_ceiling
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld


def test_ceiling_is_strictly_better_than_action_only_on_all_worlds():
    report = run_ceiling()
    for metrics in report["worlds"].values():
        assert metrics["oracle_is_evaluator_only"] is True
        assert (
            metrics["oracle_state_teacher_forced"]
            < metrics["action_only_teacher_forced"]
        )


def test_audited_transition_distributions_are_normalized():
    for factory in (RelationalWorld, NumericDynamicsWorld, ProtocolWorld):
        _trajectories, rows = collect_audited(
            factory, count=3, steps=8, agent_offset=91_000
        )
        assert rows
        for _feature, _action, _observation, distribution in rows:
            assert distribution
            assert abs(sum(distribution.values()) - 1.0) < 1e-12