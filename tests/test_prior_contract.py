from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from bayes_filter_ceiling import (  # noqa: E402
    FinitePriorBayesFilter,
    collect_finite_prior_data,
)
from prior_contract import PriorOODGuard, SupportStatus  # noqa: E402
from world import RelationalWorld  # noqa: E402


def test_nonzero_posterior_is_conditional_and_never_promotable():
    prior = tuple(range(8))
    trajectories = collect_finite_prior_data(
        RelationalWorld,
        prior_seeds=prior,
        count=1,
        steps=8,
        seed_offset=0,
        action_offset=77,
    )
    guard = PriorOODGuard(FinitePriorBayesFilter(RelationalWorld, prior))
    guard.reset()
    for action, observation in zip(
        trajectories[0].actions, trajectories[0].observations
    ):
        evidence = guard.observe(action, observation)
        assert evidence.status is SupportStatus.PRIOR_CONDITIONAL
        assert evidence.promotion_allowed is False
    assert guard.promotion_allowed is False


def test_zero_posterior_is_explicit_out_of_prior_and_fail_closed():
    declared = tuple(range(8))
    outside = tuple(range(8, 9))
    trajectories = collect_finite_prior_data(
        RelationalWorld,
        prior_seeds=outside,
        count=1,
        steps=16,
        seed_offset=0,
        action_offset=190_000,
    )
    guard = PriorOODGuard(FinitePriorBayesFilter(RelationalWorld, declared))
    guard.reset()
    statuses = []
    for action, observation in zip(
        trajectories[0].actions, trajectories[0].observations
    ):
        evidence = guard.observe(action, observation)
        statuses.append(evidence.status)
        if evidence.status is SupportStatus.OUT_OF_PRIOR_DETECTED:
            assert evidence.promotion_allowed is False
            break
    assert SupportStatus.OUT_OF_PRIOR_DETECTED in statuses
    assert guard.promotion_allowed is False