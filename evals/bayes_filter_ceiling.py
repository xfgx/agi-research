#!/usr/bin/env python3
"""Evaluator-only finite-prior Bayesian ceiling.

The filter knows each world's exact transition branches and public emission
function, but it does not know which initial hidden state was sampled.  The
prior is an explicit finite evaluator distribution over initial world seeds.
This makes the diagnostic exact for that declared prior rather than silently
turning into a learned history table.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import (  # noqa: E402
    HistoryForwardModel,
    evaluate_forecaster,
    evaluate_teacher_forced,
    observation_token,
)
from world import (  # noqa: E402
    NumericDynamicsWorld,
    ProtocolWorld,
    RelationalWorld,
    Trajectory,
)


WorldFactory = type[RelationalWorld] | type[NumericDynamicsWorld] | type[ProtocolWorld]


class FinitePriorBayesFilter:
    """Exact Bayesian filter over a declared finite initial-state prior."""

    def __init__(self, factory: WorldFactory, prior_seeds: Iterable[int]):
        self.factory = factory
        self.prior_seeds = tuple(prior_seeds)
        if not self.prior_seeds:
            raise ValueError("prior must contain at least one seed")
        self._prior = tuple(factory(seed=seed) for seed in self.prior_seeds)
        self._particles: dict[str, tuple[float, object]] = {}
        self.reset()

    @staticmethod
    def _particle_key(world) -> tuple[object, ...]:
        state = world._audit_hidden_state()
        # Relational drift_counter and the worlds' RNG cursors do not affect
        # any future observation distribution, so retaining them would create
        # an artificial combinatorial explosion in the exact filter.
        if hasattr(state, "locations"):
            return (
                state.locations,
                state.open_containers,
                state.latent_mode,
                state.latent_key,
            )
        if hasattr(state, "position"):
            return (
                state.position,
                state.velocity,
                state.friction,
                state.latent_mode,
                state.latent_key,
            )
        return (
            state.connected,
            state.sequence,
            state.buffer_size,
            state.protocol_mode,
            state.latent_key,
        )

    def reset(self) -> None:
        weight = 1.0 / len(self._prior)
        self._particles = {
            self._particle_key(world): (weight, copy.deepcopy(world))
            for world in self._prior
        }

    def _branches(self, action):
        for weight, world in self._particles.values():
            for probability, observation, next_world in (
                world._audit_transition_branches(action)
            ):
                yield weight * probability, observation, next_world

    def predict_distribution(self, action) -> dict[str, float]:
        result: dict[str, float] = {}
        for weight, observation, _next_world in self._branches(action):
            token = observation_token(observation)
            result[token] = result.get(token, 0.0) + weight
        total = sum(result.values())
        if not result or total <= 0:
            raise RuntimeError("Bayes filter has no predictive mass")
        return {token: probability / total for token, probability in result.items()}

    def condition(self, action, observed) -> None:
        target = observation_token(observed)
        next_particles: dict[str, tuple[float, object]] = {}
        for weight, observation, next_world in self._branches(action):
            if observation_token(observation) != target:
                continue
            key = self._particle_key(next_world)
            old_weight, old_world = next_particles.get(key, (0.0, next_world))
            next_particles[key] = (old_weight + weight, old_world)
        total = sum(weight for weight, _world in next_particles.values())
        if total <= 0:
            raise RuntimeError(
                "observed transition is outside the declared finite prior"
            )
        self._particles = {
            key: (weight / total, world)
            for key, (weight, world) in next_particles.items()
        }

    def advance_without_observation(self, action) -> None:
        next_particles: dict[str, tuple[float, object]] = {}
        for weight, _observation, next_world in self._branches(action):
            key = self._particle_key(next_world)
            old_weight, old_world = next_particles.get(key, (0.0, next_world))
            next_particles[key] = (old_weight + weight, old_world)
        total = sum(weight for weight, _world in next_particles.values())
        if total <= 0:
            raise RuntimeError("Bayes filter lost all predictive mass")
        self._particles = {
            key: (weight / total, world)
            for key, (weight, world) in next_particles.items()
        }


def collect_finite_prior_data(
    factory: WorldFactory,
    *,
    prior_seeds: tuple[int, ...],
    count: int,
    steps: int,
    seed_offset: int,
    action_offset: int,
) -> tuple[Trajectory, ...]:
    trajectories = []
    for index in range(count):
        world_seed = prior_seeds[(seed_offset + index) % len(prior_seeds)]
        world = factory(seed=world_seed)
        rng = random.Random(action_offset + index)
        actions = []
        observations = []
        for _ in range(steps):
            action = factory.random_action(rng)
            actions.append(action)
            observations.append(world.step(action))
        hidden = world._audit_hidden_state()
        trajectories.append(
            Trajectory(
                tuple(actions),
                tuple(observations),
                world._audit_state_digest(),
                hidden.latent_key,
            )
        )
    return tuple(trajectories)


def evaluate_filter(
    bayes_filter: FinitePriorBayesFilter,
    trajectories: tuple[Trajectory, ...],
    *,
    teacher_forced: bool,
    warmup: int = 8,
    horizon: int = 24,
) -> float:
    losses = []
    for trajectory in trajectories:
        bayes_filter.reset()
        for index in range(warmup):
            bayes_filter.condition(
                trajectory.actions[index], trajectory.observations[index]
            )
        for index in range(warmup, warmup + horizon):
            distribution = bayes_filter.predict_distribution(
                trajectory.actions[index]
            )
            target = observation_token(trajectory.observations[index])
            losses.append(-math.log(max(distribution.get(target, 0.0), 1e-12)))
            if teacher_forced:
                bayes_filter.condition(
                    trajectory.actions[index], trajectory.observations[index]
                )
            else:
                bayes_filter.advance_without_observation(
                    trajectory.actions[index]
                )
    if not losses:
        raise ValueError("no transitions were scored")
    return sum(losses) / len(losses)


def evaluate_state_oracle(
    factory: WorldFactory,
    prior_seeds: tuple[int, ...],
    trajectories: tuple[Trajectory, ...],
    *,
    seed_offset: int,
    warmup: int = 8,
    horizon: int = 24,
) -> float:
    """Score the full-state oracle on the same held-out transitions."""

    losses = []
    for index, trajectory in enumerate(trajectories):
        world = factory(seed=prior_seeds[(seed_offset + index) % len(prior_seeds)])
        for action, observation in zip(
            trajectory.actions[:warmup],
            trajectory.observations[:warmup],
        ):
            world.step(action)
        for action, observation in zip(
            trajectory.actions[warmup : warmup + horizon],
            trajectory.observations[warmup : warmup + horizon],
        ):
            distribution = world._audit_prediction_distribution(action)
            target = observation_token(observation)
            losses.append(-math.log(max(distribution.get(target, 0.0), 1e-12)))
            world.step(action)
    if not losses:
        raise ValueError("no transitions were scored")
    return sum(losses) / len(losses)


def run_bayes_filter_ceiling() -> dict[str, object]:
    # This is a bounded diagnostic, not a capability benchmark.  The prior
    # is large enough to contain distinct hidden initial states while keeping
    # the exact relational filter tractable in the local evaluator.
    prior_seeds = tuple(range(32))
    result = {}
    for name, factory in (
        ("relational", RelationalWorld),
        ("numeric_dynamics", NumericDynamicsWorld),
        ("protocol", ProtocolWorld),
    ):
        train = collect_finite_prior_data(
            factory,
            prior_seeds=prior_seeds,
            count=32,
            steps=40,
            seed_offset=0,
            action_offset=130_000,
        )
        test = collect_finite_prior_data(
            factory,
            prior_seeds=prior_seeds,
            count=16,
            steps=40,
            seed_offset=32,
            action_offset=140_000,
        )
        history = HistoryForwardModel().fit(train)
        action_only = HistoryForwardModel().fit(train, use_history=False)
        bayes_filter = FinitePriorBayesFilter(factory, prior_seeds)
        result[name] = {
            "oracle_state_teacher_forced": evaluate_state_oracle(
                factory, prior_seeds, test, seed_offset=32
            ),
            "bayes_filter_teacher_forced": evaluate_filter(
                bayes_filter, test, teacher_forced=True
            ),
            "bayes_filter_recursive": evaluate_filter(
                bayes_filter, test, teacher_forced=False
            ),
            "action_only_teacher_forced": evaluate_teacher_forced(
                action_only, test
            ).log_loss,
            "action_only_recursive": evaluate_forecaster(
                action_only, test
            ).log_loss,
            "history_teacher_forced": evaluate_teacher_forced(
                history, test
            ).log_loss,
            "history_recursive": evaluate_forecaster(history, test).log_loss,
            "finite_prior_size": len(prior_seeds),
            "filter_is_evaluator_only": True,
        }
    return {
        "phase": 1,
        "mode": "bayes_filter_ceiling",
        "worlds": result,
        "interpretation": (
            "The filter is exact for the declared finite initial-state prior; "
            "it is an evaluator-only ceiling, not an agent interface."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_bayes_filter_ceiling(), indent=2, sort_keys=True))