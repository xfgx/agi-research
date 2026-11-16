from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from bayes_filter_ceiling import (  # noqa: E402
    FinitePriorBayesFilter,
    collect_finite_prior_data,
    evaluate_filter,
)
from forward_model import observation_token  # noqa: E402
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


def test_transition_branches_match_audited_emission_distribution():
    for factory in (RelationalWorld, NumericDynamicsWorld, ProtocolWorld):
        world = factory(seed=17)
        action = factory.random_action(__import__("random").Random(19))
        branches = world._audit_transition_branches(action)
        from_branches = {}
        for probability, observation, _next_world in branches:
            token = observation_token(observation)
            from_branches[token] = from_branches.get(token, 0.0) + probability
        assert abs(sum(from_branches.values()) - 1.0) < 1e-12
        assert from_branches == world._audit_prediction_distribution(action)


def test_finite_prior_filter_scores_teacher_forced_and_recursive_paths():
    prior = tuple(range(16))
    trajectories = collect_finite_prior_data(
        RelationalWorld,
        prior_seeds=prior,
        count=2,
        steps=16,
        seed_offset=0,
        action_offset=900,
    )
    bayes_filter = FinitePriorBayesFilter(RelationalWorld, prior)
    teacher = evaluate_filter(
        bayes_filter, trajectories, teacher_forced=True, warmup=4, horizon=8
    )
    recursive = evaluate_filter(
        bayes_filter, trajectories, teacher_forced=False, warmup=4, horizon=8
    )
    assert teacher >= 0.0
    assert recursive >= 0.0