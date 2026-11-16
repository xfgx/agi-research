"""Bounded forward-model experiment for Phase 1.

The model predicts coarse public observation tokens from public history and a
future action sequence.  It never receives the world's hidden state and never
asks the world for a counterfactual answer.

This is intentionally a small empirical model, not a claim that a Markov
table is a general world model.  Its value here is methodological: it makes
the no-oracle acceptance boundary measurable before introducing synthesis or
goals.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random
from typing import Iterable, Mapping, Sequence

from world import Action, Observation, RelationalWorld, Trajectory, run_random_episode


Token = str
Distribution = dict[Token, float]


def observation_token(observation: Observation) -> Token:
    """Canonicalize only what the agent can observe.

    The public token preserves the consequence class, acceptance, and the
    small signal/value fields.  No private world field is consulted.
    """

    payload = observation.payload
    fields = {
        "event": payload.get("event"),
        "accepted": payload.get("accepted"),
        "signal": payload.get("signal"),
        "value": payload.get("value"),
        "drift_observed": payload.get("drift_observed"),
        "position_band": payload.get("position_band"),
        "velocity_band": payload.get("velocity_band"),
        "noise": payload.get("noise"),
        "protocol_code": payload.get("protocol_code"),
        "buffer_band": payload.get("buffer_band"),
    }
    return repr((observation.action, tuple(sorted(fields.items()))))


def action_token(action: Action) -> Token:
    return repr((action.name, action.argument))


@dataclass(frozen=True)
class ForecastMetrics:
    horizon: int
    transitions: int
    log_loss: float
    calibration_error: float
    top1_accuracy: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "horizon": self.horizon,
            "transitions": self.transitions,
            "log_loss": self.log_loss,
            "calibration_error": self.calibration_error,
            "top1_accuracy": self.top1_accuracy,
        }


class HistoryForwardModel:
    """A smoothed first-order public-history model.

    It estimates P(next observation token | previous observation token, action).
    The conditional context is deliberately explicit so the shuffled-history
    ablation can remove temporal information without changing the API.
    """

    def __init__(self, *, smoothing: float = 0.25) -> None:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self._vocabulary: tuple[Token, ...] = ()
        self._conditional: dict[tuple[Token, Token], Counter[Token]] = {}
        self._by_action: dict[Token, Counter[Token]] = {}
        self._global: Counter[Token] = Counter()
        self._fitted = False

    def fit(
        self,
        trajectories: Sequence[Trajectory],
        *,
        shuffle_history_seed: int | None = None,
        use_history: bool = True,
    ) -> "HistoryForwardModel":
        if not trajectories:
            raise ValueError("at least one trajectory is required")
        rows: list[tuple[Token, Token, Token]] = []
        for trajectory in trajectories:
            if not trajectory.observations:
                continue
            previous = "<START>"
            for action, observation in zip(
                trajectory.actions, trajectory.observations
            ):
                rows.append(
                    (
                        previous if use_history else "<START>",
                        action_token(action),
                        observation_token(observation),
                    )
                )
                previous = observation_token(observation)
        if not rows:
            raise ValueError("trajectories contain no transitions")

        if shuffle_history_seed is not None:
            rng = random.Random(shuffle_history_seed)
            contexts = [row[0] for row in rows]
            rng.shuffle(contexts)
            rows = [
                (contexts[index], action, target)
                for index, (_, action, target) in enumerate(rows)
            ]

        vocabulary = sorted({target for _, _, target in rows})
        self._vocabulary = tuple(vocabulary)
        self._conditional = defaultdict(Counter)
        self._by_action = defaultdict(Counter)
        self._global = Counter()
        for previous, action, target in rows:
            self._conditional[(previous, action)][target] += 1
            self._by_action[action][target] += 1
            self._global[target] += 1
        self._fitted = True
        return self

    def predict_distribution(
        self, previous_token: Token, action: Action
    ) -> Distribution:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        action_key = action_token(action)
        counts = self._conditional.get((previous_token, action_key))
        if not counts:
            counts = self._by_action.get(action_key)
        if not counts:
            counts = self._global
        total = sum(counts.values()) + self.smoothing * len(self._vocabulary)
        return {
            token: (counts.get(token, 0) + self.smoothing) / total
            for token in self._vocabulary
        }

    def forecast(
        self,
        history: Sequence[Observation],
        future_actions: Sequence[Action],
    ) -> tuple[Distribution, ...]:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        previous = observation_token(history[-1]) if history else "<START>"
        predictions: list[Distribution] = []
        for action in future_actions:
            distribution = self.predict_distribution(previous, action)
            predictions.append(distribution)
            previous = max(
                distribution, key=lambda token: (distribution[token], token)
            )
        return tuple(predictions)


class SmoothedHistoryBaseline(HistoryForwardModel):
    """A shrinkage baseline with context-frequency interpolation.

    The model estimates a smoothed public-history distribution, then shrinks
    sparse context cells toward the action-only distribution.  This is a
    stronger non-belief baseline than a fixed fallback and must be measured
    before crediting a latent-state model for gains.
    """

    def __init__(
        self, *, smoothing: float = 0.25, interpolation_strength: float = 4.0
    ) -> None:
        super().__init__(smoothing=smoothing)
        if interpolation_strength <= 0:
            raise ValueError("interpolation_strength must be positive")
        self.interpolation_strength = interpolation_strength

    def predict_distribution(
        self, previous_token: Token, action: Action
    ) -> Distribution:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        action_key = action_token(action)
        context_counts = self._conditional.get((previous_token, action_key))
        action_counts = self._by_action.get(action_key)
        if not action_counts:
            action_counts = self._global

        vocabulary_size = len(self._vocabulary)

        def smoothed(counts: Counter[Token]) -> Distribution:
            total = sum(counts.values()) + self.smoothing * vocabulary_size
            return {
                token: (counts.get(token, 0) + self.smoothing) / total
                for token in self._vocabulary
            }

        action_distribution = smoothed(action_counts)
        if not context_counts:
            return action_distribution
        context_distribution = smoothed(context_counts)
        count = sum(context_counts.values())
        context_weight = count / (count + self.interpolation_strength)
        return {
            token: (
                context_weight * context_distribution[token]
                + (1.0 - context_weight) * action_distribution[token]
            )
            for token in self._vocabulary
        }


class PersistenceBaseline:
    """Predict the last public observation token at every future step."""

    def __init__(self, vocabulary: Iterable[Token]) -> None:
        self._vocabulary = tuple(sorted(set(vocabulary)))
        if not self._vocabulary:
            raise ValueError("vocabulary must not be empty")

    def forecast(
        self,
        history: Sequence[Observation],
        future_actions: Sequence[Action],
    ) -> tuple[Distribution, ...]:
        previous = observation_token(history[-1]) if history else self._vocabulary[0]
        predictions: list[Distribution] = []
        for _ in future_actions:
            predictions.append(
                {
                    token: 1.0 if token == previous else 0.0
                    for token in self._vocabulary
                }
            )
        return tuple(predictions)


def evaluate_forecaster(
    model: HistoryForwardModel | PersistenceBaseline,
    trajectories: Sequence[Trajectory],
    *,
    warmup: int = 8,
    horizon: int = 24,
) -> ForecastMetrics:
    if warmup < 1 or horizon < 1:
        raise ValueError("warmup and horizon must be positive")
    losses: list[float] = []
    confidences: list[float] = []
    correct: list[bool] = []
    for trajectory in trajectories:
        if len(trajectory.observations) < warmup + horizon:
            continue
        history = trajectory.observations[:warmup]
        actions = trajectory.actions[warmup : warmup + horizon]
        actual = trajectory.observations[warmup : warmup + horizon]
        distributions = model.forecast(history, actions)
        for distribution, observation in zip(distributions, actual):
            target = observation_token(observation)
            probability = distribution.get(target, 0.0)
            losses.append(-math.log(max(probability, 1e-12)))
            predicted, confidence = max(
                distribution.items(), key=lambda item: (item[1], item[0])
            )
            confidences.append(confidence)
            correct.append(predicted == target)
    if not losses:
        raise ValueError("no trajectory contains the requested horizon")
    # Expected calibration error over ten fixed confidence bins.
    calibration = 0.0
    for low_index in range(10):
        low = low_index / 10
        high = (low_index + 1) / 10
        members = [
            index
            for index, confidence in enumerate(confidences)
            if low <= confidence < high or (low_index == 9 and confidence == 1)
        ]
        if members:
            accuracy = sum(correct[index] for index in members) / len(members)
            mean_confidence = sum(confidences[index] for index in members) / len(
                members
            )
            calibration += (
                len(members) / len(confidences)
            ) * abs(accuracy - mean_confidence)
    return ForecastMetrics(
        horizon=horizon,
        transitions=len(losses),
        log_loss=sum(losses) / len(losses),
        calibration_error=calibration,
        top1_accuracy=sum(correct) / len(correct),
    )


def evaluate_teacher_forced(
    model: HistoryForwardModel | PersistenceBaseline,
    trajectories: Sequence[Trajectory],
    *,
    warmup: int = 8,
    horizon: int = 24,
) -> ForecastMetrics:
    """Score one-step predictions using the realized previous observation.

    This is diagnostic only. It is intentionally separate from
    ``evaluate_forecaster`` so teacher-forced skill cannot be mistaken for
    free-running multi-step skill.
    """

    if warmup < 1 or horizon < 1:
        raise ValueError("warmup and horizon must be positive")
    losses: list[float] = []
    confidences: list[float] = []
    correct: list[bool] = []
    for trajectory in trajectories:
        if len(trajectory.observations) < warmup + horizon:
            continue
        for index in range(warmup, warmup + horizon):
            previous = trajectory.observations[index - 1 : index]
            distribution = model.predict_distribution(
                observation_token(previous[0]), trajectory.actions[index]
            ) if isinstance(model, HistoryForwardModel) else model.forecast(
                previous, (trajectory.actions[index],)
            )[0]
            target = observation_token(trajectory.observations[index])
            losses.append(-math.log(max(distribution.get(target, 0.0), 1e-12)))
            predicted, confidence = max(
                distribution.items(), key=lambda item: (item[1], item[0])
            )
            confidences.append(confidence)
            correct.append(predicted == target)
    if not losses:
        raise ValueError("no trajectory contains the requested horizon")
    calibration = 0.0
    for bucket in range(10):
        members = [
            index
            for index, confidence in enumerate(confidences)
            if bucket / 10 <= confidence < (bucket + 1) / 10
            or (bucket == 9 and confidence == 1)
        ]
        if members:
            accuracy = sum(correct[index] for index in members) / len(members)
            mean_confidence = sum(confidences[index] for index in members) / len(
                members
            )
            calibration += len(members) / len(confidences) * abs(
                accuracy - mean_confidence
            )
    return ForecastMetrics(
        horizon=horizon,
        transitions=len(losses),
        log_loss=sum(losses) / len(losses),
        calibration_error=calibration,
        top1_accuracy=sum(correct) / len(correct),
    )


def collect_phase1_data(
    *,
    train_count: int = 64,
    test_count: int = 32,
    steps: int = 40,
    world_factory=RelationalWorld,
) -> tuple[tuple[Trajectory, ...], tuple[Trajectory, ...]]:
    if train_count < 1 or test_count < 1 or steps < 25:
        raise ValueError("need positive counts and at least 25 steps")
    train = tuple(
        run_random_episode(
            world_factory(seed=50_000 + index),
            agent_seed=60_000 + index,
            steps=steps,
        )
        for index in range(train_count)
    )
    test = tuple(
        run_random_episode(
            world_factory(seed=70_000 + index),
            agent_seed=80_000 + index,
            steps=steps,
        )
        for index in range(test_count)
    )
    return train, test


def run_phase1_evaluation(
    *, train_count: int = 64, test_count: int = 32, steps: int = 40
) -> dict[str, object]:
    train, test = collect_phase1_data(
        train_count=train_count, test_count=test_count, steps=steps
    )
    model = HistoryForwardModel().fit(train)
    action_only = HistoryForwardModel().fit(train, use_history=False)
    shuffled = HistoryForwardModel().fit(train, shuffle_history_seed=12345)
    vocabulary = set(model._vocabulary)
    persistence = PersistenceBaseline(vocabulary)
    metrics = {
        "history_model": evaluate_forecaster(model, test).to_dict(),
        "history_model_teacher_forced": evaluate_teacher_forced(
            model, test
        ).to_dict(),
        "action_only": evaluate_forecaster(action_only, test).to_dict(),
        "persistence": evaluate_forecaster(persistence, test).to_dict(),
        "shuffled_history": evaluate_forecaster(shuffled, test).to_dict(),
    }
    criterion = (
        metrics["history_model"]["log_loss"]
        < metrics["action_only"]["log_loss"]
        and
        metrics["history_model"]["log_loss"]
        < metrics["persistence"]["log_loss"]
        and metrics["history_model"]["log_loss"]
        < metrics["shuffled_history"]["log_loss"]
    )
    return {
        "phase": 1,
        "mode": "public_history_forward_prediction",
        "train_episodes": train_count,
        "test_episodes": test_count,
        "steps_per_episode": steps,
        "forecast_warmup": 8,
        "forecast_horizon": 24,
        "metrics": metrics,
        "criterion": {
            "history_model_strictly_better_than_action_only": (
                metrics["history_model"]["log_loss"]
                < metrics["action_only"]["log_loss"]
            ),
            "history_model_strictly_better_than_persistence": (
                metrics["history_model"]["log_loss"]
                < metrics["persistence"]["log_loss"]
            ),
            "history_model_strictly_better_than_shuffled_history": (
                metrics["history_model"]["log_loss"]
                < metrics["shuffled_history"]["log_loss"]
            ),
            "passed": criterion,
            "interpretation": (
                "relative predictive evidence only; no world-truth oracle "
                "is used for promotion"
            ),
        },
    }