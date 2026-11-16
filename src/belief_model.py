"""A small public-history-only discrete belief model.

This is a diagnostic HMM, not an AGI claim.  It learns action-conditioned
transition and emission tables with Baum-Welch, then filters over the latent
state without access to evaluator hooks or hidden world state.
"""
from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Sequence

from forward_model import Action, Distribution, Token, action_token, observation_token
from world import Trajectory


def _normalize(values: Sequence[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


class DiscreteBeliefModel:
    """Action-conditioned HMM trained only from public trajectories."""

    def __init__(
        self,
        *,
        n_states: int = 3,
        iterations: int = 12,
        smoothing: float = 0.1,
        seed: int = 17,
    ) -> None:
        if n_states < 2:
            raise ValueError("n_states must be at least two")
        if iterations < 1 or smoothing <= 0:
            raise ValueError("iterations must be positive and smoothing > 0")
        self.n_states = n_states
        self.iterations = iterations
        self.smoothing = smoothing
        self.seed = seed
        self._actions: tuple[Token, ...] = ()
        self._vocabulary: tuple[Token, ...] = ()
        self._action_index: dict[Token, int] = {}
        self._observation_index: dict[Token, int] = {}
        self._pi: list[float] = []
        self._transition: list[list[list[float]]] = []
        self._emission: list[list[list[float]]] = []
        self._fitted = False

    def fit(self, trajectories: Sequence[Trajectory]) -> "DiscreteBeliefModel":
        if not trajectories:
            raise ValueError("at least one trajectory is required")
        action_tokens = sorted(
            {
                action_token(action)
                for trajectory in trajectories
                for action in trajectory.actions
            }
        )
        observation_tokens = sorted(
            {
                observation_token(observation)
                for trajectory in trajectories
                for observation in trajectory.observations
            }
        )
        if not action_tokens or not observation_tokens:
            raise ValueError("trajectories contain no trainable transitions")
        self._actions = tuple(action_tokens)
        self._vocabulary = tuple(observation_tokens)
        self._action_index = {
            token: index for index, token in enumerate(self._actions)
        }
        self._observation_index = {
            token: index for index, token in enumerate(self._vocabulary)
        }
        rng = random.Random(self.seed)
        k = self.n_states
        action_count = len(self._actions)
        observation_count = len(self._vocabulary)

        self._pi = [1.0 / k] * k
        self._transition = []
        self._emission = []
        for _ in range(action_count):
            transition = []
            emission = []
            for state in range(k):
                row = [
                    0.2 / max(k - 1, 1) if target != state else 0.8
                    for target in range(k)
                ]
                jitter = [0.95 + 0.1 * rng.random() for _ in row]
                transition.append(_normalize([a * b for a, b in zip(row, jitter)]))
                emission.append(
                    _normalize([0.5 + rng.random() for _ in range(observation_count)])
                )
            self._transition.append(transition)
            self._emission.append(emission)

        sequences = [
            (
                [self._action_index[action_token(action)] for action in trajectory.actions],
                [
                    self._observation_index[observation_token(observation)]
                    for observation in trajectory.observations
                ],
            )
            for trajectory in trajectories
        ]
        for _ in range(self.iterations):
            pi_counts = [self.smoothing] * k
            transition_counts = [
                [[self.smoothing] * k for _ in range(k)]
                for _ in range(action_count)
            ]
            emission_counts = [
                [[self.smoothing] * observation_count for _ in range(k)]
                for _ in range(action_count)
            ]
            for actions, observations in sequences:
                if not observations:
                    continue
                alpha, scales = self._forward(actions, observations)
                beta = self._backward(actions, observations, scales)
                gamma = []
                for index in range(len(observations)):
                    row = _normalize(
                        [
                            alpha[index][state] * beta[index][state]
                            for state in range(k)
                        ]
                    )
                    gamma.append(row)
                for state in range(k):
                    pi_counts[state] += gamma[0][state]
                for index, action_index in enumerate(actions):
                    for state in range(k):
                        emission_counts[action_index][state][
                            observations[index]
                        ] += gamma[index][state]
                for index in range(1, len(observations)):
                    action_index = actions[index]
                    weights = [[0.0] * k for _ in range(k)]
                    for previous in range(k):
                        for state in range(k):
                            weights[previous][state] = (
                                alpha[index - 1][previous]
                                * self._transition[action_index][previous][state]
                                * self._emission[action_index][state][
                                    observations[index]
                                ]
                                * beta[index][state]
                            )
                    normalizer = sum(
                        value for row in weights for value in row
                    )
                    if normalizer <= 0:
                        continue
                    for previous in range(k):
                        for state in range(k):
                            transition_counts[action_index][previous][state] += (
                                weights[previous][state] / normalizer
                            )
            self._pi = _normalize(pi_counts)
            for action_index in range(action_count):
                for previous in range(k):
                    self._transition[action_index][previous] = _normalize(
                        transition_counts[action_index][previous]
                    )
                for state in range(k):
                    self._emission[action_index][state] = _normalize(
                        emission_counts[action_index][state]
                    )
        self._fitted = True
        return self

    def _forward(self, actions, observations):
        alpha = []
        scales = []
        for index, observation_index in enumerate(observations):
            action_index = actions[index]
            if index == 0:
                row = [
                    self._pi[state]
                    * self._emission[action_index][state][observation_index]
                    for state in range(self.n_states)
                ]
            else:
                row = [
                    self._emission[action_index][state][observation_index]
                    * sum(
                        alpha[index - 1][previous]
                        * self._transition[action_index][previous][state]
                        for previous in range(self.n_states)
                    )
                    for state in range(self.n_states)
                ]
            scale = sum(row)
            scales.append(max(scale, 1e-12))
            alpha.append([value / max(scale, 1e-12) for value in row])
        return alpha, scales

    def _backward(self, actions, observations, scales):
        beta = [[0.0] * self.n_states for _ in observations]
        beta[-1] = [1.0] * self.n_states
        for index in range(len(observations) - 2, -1, -1):
            action_index = actions[index + 1]
            for previous in range(self.n_states):
                beta[index][previous] = sum(
                    self._transition[action_index][previous][state]
                    * self._emission[action_index][state][observations[index + 1]]
                    * beta[index + 1][state]
                    for state in range(self.n_states)
                )
            scale = max(scales[index + 1], 1e-12)
            beta[index] = [value / scale for value in beta[index]]
        return beta

    def initial_belief(self) -> tuple[float, ...]:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        return tuple(self._pi)

    def _action_row(self, action: Action) -> int:
        token = action_token(action)
        if token not in self._action_index:
            raise ValueError("action was not present during belief-model fitting")
        return self._action_index[token]

    def predict_from_belief(
        self, belief: Sequence[float], action: Action
    ) -> tuple[tuple[float, ...], Distribution]:
        action_index = self._action_row(action)
        next_belief = [
            sum(
                belief[previous]
                * self._transition[action_index][previous][state]
                for previous in range(self.n_states)
            )
            for state in range(self.n_states)
        ]
        observation_distribution = {
            token: sum(
                next_belief[state] * self._emission[action_index][state][index]
                for state in range(self.n_states)
            )
            for index, token in enumerate(self._vocabulary)
        }
        return tuple(_normalize(next_belief)), observation_distribution

    def update_belief(
        self, belief: Sequence[float], action: Action, observation
    ) -> tuple[float, ...]:
        action_index = self._action_row(action)
        next_belief, _distribution = self.predict_from_belief(belief, action)
        observation_index = self._observation_index.get(
            observation_token(observation)
        )
        if observation_index is None:
            return next_belief
        posterior = [
            next_belief[state]
            * self._emission[action_index][state][observation_index]
            for state in range(self.n_states)
        ]
        return tuple(_normalize(posterior))

    def forecast(
        self,
        history,
        future_actions: Sequence[Action],
        *,
        history_actions: Sequence[Action] | None = None,
    ) -> tuple[Distribution, ...]:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        if history and history_actions is None:
            raise ValueError("history_actions are required to filter history")
        if history_actions is not None and len(history_actions) != len(history):
            raise ValueError("history and history_actions must have equal length")
        belief = self.initial_belief()
        for action, observation in zip(
            history_actions or (), history
        ):
            belief = self.update_belief(
                belief, action, observation
            )
        predictions = []
        for action in future_actions:
            belief, distribution = self.predict_from_belief(belief, action)
            predictions.append(distribution)
        return tuple(predictions)

    def filter_history(self, actions, observations) -> tuple[float, ...]:
        belief = self.initial_belief()
        for action, observation in zip(actions, observations):
            belief = self.update_belief(belief, action, observation)
        return belief