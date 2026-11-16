from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from bayes_filter_ceiling import collect_finite_prior_data  # noqa: E402
from belief_model import DiscreteBeliefModel  # noqa: E402
from world import RelationalWorld  # noqa: E402


def test_baum_welch_belief_predictions_are_normalized():
    train = collect_finite_prior_data(
        RelationalWorld,
        prior_seeds=tuple(range(8)),
        count=8,
        steps=25,
        seed_offset=0,
        action_offset=500,
    )
    model = DiscreteBeliefModel(n_states=3, iterations=3).fit(train)
    belief = model.initial_belief()
    assert abs(sum(belief) - 1.0) < 1e-9
    action = train[0].actions[4]
    next_belief, distribution = model.predict_from_belief(belief, action)
    assert abs(sum(next_belief) - 1.0) < 1e-9
    assert abs(sum(distribution.values()) - 1.0) < 1e-9


def test_belief_update_consumes_public_observations_only():
    train = collect_finite_prior_data(
        RelationalWorld,
        prior_seeds=tuple(range(8)),
        count=4,
        steps=16,
        seed_offset=0,
        action_offset=700,
    )
    model = DiscreteBeliefModel(n_states=3, iterations=2).fit(train)
    belief = model.initial_belief()
    for action, observation in zip(train[0].actions, train[0].observations):
        belief = model.update_belief(belief, action, observation)
    assert all(value >= 0 for value in belief)
    assert abs(sum(belief) - 1.0) < 1e-9