#!/usr/bin/env python3
"""Qwen-only recursive held-out world-model prediction and calibration."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from bayes_filter_ceiling import collect_finite_prior_data  # noqa: E402
from forward_model import SmoothedHistoryBaseline, observation_token  # noqa: E402
from live_model_prediction_bench import _public_observation  # noqa: E402
from world import Observation, NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
WORLD_FACTORIES = (
    ("relational", RelationalWorld),
    ("numeric_dynamics", NumericDynamicsWorld),
    ("protocol", ProtocolWorld),
)


def _request(key: str, prompt: str) -> tuple[list[dict[str, object]], float]:
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_recursive_predictions",
            "description": "Return one probability vector per future step.",
            "parameters": {
                "type": "object",
                "properties": {
                    "predictions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "step_id": {"type": "string"},
                                "probabilities": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                            },
                            "required": ["step_id", "probabilities"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["predictions"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            continue
        value = json.loads(arguments)
        if isinstance(value, dict) and isinstance(value.get("predictions"), list):
            return value["predictions"], (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no recursive predictions")


def _make_cases(
    factory,
    count: int,
    horizon: int,
) -> tuple[list[dict[str, object]], object]:
    prior = tuple(range(32))
    train = collect_finite_prior_data(
        factory, prior_seeds=prior, count=32, steps=12,
        seed_offset=0, action_offset=210_000,
    )
    test = collect_finite_prior_data(
        factory, prior_seeds=prior, count=count, steps=12,
        seed_offset=8, action_offset=220_000,
    )
    observations = [
        observation
        for trajectory in (*train, *test)
        for observation in trajectory.observations
    ]
    token_to_observation = {
        observation_token(observation): _public_observation(observation)
        for observation in observations
    }
    tokens_by_action = defaultdict(list)
    for token, observation in token_to_observation.items():
        tokens_by_action[observation["action"]].append(token)
    baseline = SmoothedHistoryBaseline().fit(train)
    cases = []
    for trajectory_index, trajectory in enumerate(test):
        history = trajectory.observations[:4]
        future_actions = trajectory.actions[4 : 4 + horizon]
        steps = []
        for step_index, action in enumerate(future_actions):
            options = [
                {
                    "option_id": f"o{index}",
                    "observation": token_to_observation[token],
                }
                for index, token in enumerate(sorted(tokens_by_action[action.name]))
            ]
            target_token = observation_token(
                trajectory.observations[4 + step_index]
            )
            target = sorted(tokens_by_action[action.name]).index(target_token)
            steps.append({
                "step_id": f"s{step_index}",
                "action": action.to_dict(),
                "options": options,
                "target_option": target,
            })
        cases.append({
            "case_id": f"{factory.__name__}-{trajectory_index}",
            "history": [_public_observation(observation) for observation in history],
            "future_steps": steps,
            "baseline_distributions": baseline.forecast(history, future_actions),
        })
    return cases, baseline


def _public_case(case: dict[str, object]) -> dict[str, object]:
    return {
        "case_id": case["case_id"],
        "history": case["history"],
        "future_steps": [
            {
                "step_id": step["step_id"],
                "action": step["action"],
                "options": step["options"],
            }
            for step in case["future_steps"]
        ],
    }


def _score(
    predictions: list[dict[str, object]],
    case: dict[str, object],
) -> dict[str, object]:
    by_id = {
        item.get("step_id"): item
        for item in predictions
        if isinstance(item, dict)
    }
    losses = []
    correct = []
    confidences = []
    invalid = 0
    for step in case["future_steps"]:
        item = by_id.get(step["step_id"])
        values = item.get("probabilities") if item else None
        option_count = len(step["options"])
        if (
            not isinstance(values, list)
            or len(values) != option_count
            or any(
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                for value in values
            )
            or sum(values) <= 0
        ):
            invalid += 1
            continue
        total = sum(values)
        values = [value / total for value in values]
        target = step["target_option"]
        losses.append(-math.log(max(values[target], 1e-12)))
        confidence = max(values)
        confidences.append(confidence)
        correct.append(values.index(confidence) == target)
    return {
        "losses": losses,
        "correct": correct,
        "confidences": confidences,
        "invalid": invalid,
    }


def _ece(correct: list[bool], confidences: list[float]) -> float | None:
    if not correct:
        return None
    total = len(correct)
    result = 0.0
    for bucket in range(10):
        members = [
            index for index, confidence in enumerate(confidences)
            if bucket / 10 <= confidence < (bucket + 1) / 10
            or bucket == 9 and confidence == 1
        ]
        if members:
            accuracy = sum(correct[index] for index in members) / len(members)
            mean_conf = sum(confidences[index] for index in members) / len(members)
            result += len(members) / total * abs(accuracy - mean_conf)
    return result


def _baseline_scores(case: dict[str, object]) -> tuple[list[float], list[bool], list[float]]:
    losses = []
    correct = []
    confidences = []
    for step, distribution in zip(
        case["future_steps"], case["baseline_distributions"]
    ):
        options = [
            observation_token_value["observation"]
            for observation_token_value in step["options"]
        ]
        target = step["target_option"]
        values = []
        for option in options:
            token = observation_token(
                Observation(0, option["action"], option["payload"])
            )
            values.append(distribution.get(token, 0.0))
        total = sum(values)
        values = [value / total for value in values] if total else [1 / len(values)] * len(values)
        maximum = max(values)
        losses.append(-math.log(max(values[target], 1e-12)))
        confidences.append(maximum)
        correct.append(values.index(maximum) == target)
    return losses, correct, confidences


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    count = int(os.environ.get("LIVE_CASES_PER_WORLD", "4"))
    horizon = int(os.environ.get("LIVE_HORIZON", "4"))
    if not 1 <= count <= 8:
        raise SystemExit("LIVE_CASES_PER_WORLD must be between 1 and 8")
    if not 1 <= horizon <= 8:
        raise SystemExit("LIVE_HORIZON must be between 1 and 8")
    selected = os.environ.get("LIVE_WORLDS")
    selected_worlds = (
        set(selected.split(","))
        if selected
        else {name for name, _ in WORLD_FACTORIES}
    )
    known_worlds = {name for name, _ in WORLD_FACTORIES}
    unknown_worlds = selected_worlds - known_worlds
    if unknown_worlds:
        raise SystemExit(
            "LIVE_WORLDS contains unknown names: "
            + ",".join(sorted(unknown_worlds))
        )
    worlds = {}
    total_calls = 0
    for name, factory in WORLD_FACTORIES:
        if name not in selected_worlds:
            continue
        cases, _ = _make_cases(factory, count, horizon)
        instruction = (
            "Forecast a hidden environment recursively. You receive only the "
            "initial public history, a sequence of future actions, and exhaustive "
            "public outcome options for each step. Do not use hidden state or "
            "future observations. Return one normalized probability vector for "
            "each future step through submit_recursive_predictions.\n\n"
        )
        qwen_loss = []
        qwen_correct = []
        qwen_conf = []
        baseline_loss = []
        baseline_correct = []
        baseline_conf = []
        invalid = 0
        unavailable = 0
        total_latency = 0.0
        errors = []
        for case in cases:
            try:
                prompt = instruction + json.dumps(
                    {"cases": [_public_case(case)]},
                    ensure_ascii=False,
                )
                predictions, latency = _request(key, prompt)
                total_calls += 1
                total_latency += latency
                scored = _score(predictions, case)
                qwen_loss.extend(scored["losses"])
                qwen_correct.extend(scored["correct"])
                qwen_conf.extend(scored["confidences"])
                invalid += scored["invalid"]
            except urllib.error.HTTPError as exc:
                total_calls += 1
                unavailable += 1
                errors.append({"type": type(exc).__name__, "http_status": exc.code})
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                total_calls += 1
                unavailable += 1
                errors.append({"type": type(exc).__name__})
            base = _baseline_scores(case)
            baseline_loss.extend(base[0])
            baseline_correct.extend(base[1])
            baseline_conf.extend(base[2])
        error = errors if errors else None
        worlds[name] = {
            "cases": len(cases),
            "horizon": horizon,
            "qwen": {
                "valid_steps": len(qwen_loss),
                "invalid_steps": invalid,
                "unavailable_requests": unavailable,
                "log_loss": sum(qwen_loss) / len(qwen_loss) if qwen_loss else None,
                "top1_accuracy": sum(qwen_correct) / len(qwen_correct) if qwen_correct else None,
                "calibration_error": _ece(qwen_correct, qwen_conf),
                "latency_ms": round(total_latency, 2),
                "error": error,
            },
            "smoothed_history_recursive": {
                "valid_steps": len(baseline_loss),
                "log_loss": sum(baseline_loss) / len(baseline_loss),
                "top1_accuracy": sum(baseline_correct) / len(baseline_correct),
                "calibration_error": _ece(baseline_correct, baseline_conf),
            },
        }
    return {
        "mode": "live_qwen_recursive_world_model",
        "model": MODEL,
        "cases_per_world": count,
        "horizon": horizon,
        "worlds": worlds,
        "api_calls": total_calls,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))