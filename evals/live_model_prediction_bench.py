#!/usr/bin/env python3
"""Bounded live prediction benchmark against the Adaption Responses API.

The models see only public histories and the next action.  The local world
reveals outcomes only after the prediction is frozen.  Raw provider responses
and credentials are intentionally never printed or persisted.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from bayes_filter_ceiling import collect_finite_prior_data  # noqa: E402
from forward_model import (  # noqa: E402
    SmoothedHistoryBaseline,
    action_token,
    observation_token,
)
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODELS = ("stack:deepseek-v4-flash-1", "stack:qwen3-5-397b-1")


def _public_observation(observation):
    return {
        "time": observation.time,
        "action": observation.action,
        "payload": dict(observation.payload),
    }


def _extract_predictions(payload):
    for item in payload.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        arguments = item.get("arguments")
        if isinstance(arguments, str):
            value = json.loads(arguments)
            if isinstance(value, dict) and isinstance(value.get("predictions"), list):
                return value["predictions"]
    text = payload.get("output_text")
    if isinstance(text, str):
        value = json.loads(text)
        if isinstance(value, dict) and isinstance(value.get("predictions"), list):
            return value["predictions"]
    raise ValueError("provider returned no structured predictions")


def _request(api_key: str, model: str, prompt: str):
    body = {
        "model": model,
        "input": prompt,
        "store": False,
        "tools": [
            {
                "type": "function",
                "name": "submit_predictions",
                "description": "Submit one probability vector for every case.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "predictions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "case_id": {"type": "string"},
                                    "probabilities": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                    },
                                },
                                "required": ["case_id", "probabilities"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["predictions"],
                    "additionalProperties": False,
                },
                "strict": True,
            }
        ],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.loads(response.read())
    return _extract_predictions(result), (time.perf_counter() - started) * 1000


def _make_cases(factory):
    prior = tuple(range(32))
    train = collect_finite_prior_data(
        factory,
        prior_seeds=prior,
        count=32,
        steps=12,
        seed_offset=0,
        action_offset=210_000,
    )
    test = collect_finite_prior_data(
        factory,
        prior_seeds=prior,
        count=4,
        steps=12,
        seed_offset=8,
        action_offset=220_000,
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
    baseline = SmoothedHistoryBaseline().fit(train)
    cases = []
    for trajectory_index, trajectory in enumerate(test):
        history = trajectory.observations[:4]
        previous_token = observation_token(history[-1])
        for step_index in (4, 6):
            action = trajectory.actions[step_index]
            action_tokens = sorted(
                token
                for token, observation in token_to_observation.items()
                if observation["action"] == action.name
            )
            options = [
                {
                    "option_id": f"o{index}",
                    "observation": token_to_observation[token],
                }
                for index, token in enumerate(action_tokens)
            ]
            target = action_tokens.index(
                observation_token(trajectory.observations[step_index])
            )
            distribution = baseline.predict_distribution(previous_token, action)
            option_mass = sum(distribution.get(token, 0.0) for token in action_tokens)
            baseline_probability = distribution.get(
                observation_token(trajectory.observations[step_index]), 0.0
            ) / max(option_mass, 1e-12)
            cases.append(
                {
                    "case_id": f"{factory.__name__}-{trajectory_index}-{step_index}",
                    "history": [_public_observation(observation) for observation in history],
                    "next_action": action.to_dict(),
                    "options": options,
                    "target_option": target,
                    "baseline_probability": baseline_probability,
                    "option_count": len(action_tokens),
                }
            )
    return cases


def _score_predictions(predictions, cases):
    by_id = {
        item.get("case_id"): item
        for item in predictions
        if isinstance(item, dict)
    }
    losses = []
    correct = []
    invalid = 0
    for case in cases:
        item = by_id.get(case["case_id"])
        probabilities = item.get("probabilities") if item else None
        if (
            not isinstance(probabilities, list)
            or len(probabilities) != case["option_count"]
            or any(
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                for value in probabilities
            )
            or sum(probabilities) <= 0
        ):
            invalid += 1
            continue
        total = sum(probabilities)
        probabilities = [value / total for value in probabilities]
        target = case["target_option"]
        losses.append(-math.log(max(probabilities[target], 1e-12)))
        correct.append(max(range(len(probabilities)), key=probabilities.__getitem__) == target)
    return {
        "cases": len(cases),
        "valid_predictions": len(losses),
        "invalid_predictions": invalid,
        "log_loss": sum(losses) / len(losses) if losses else None,
        "top1_accuracy": sum(correct) / len(correct) if correct else None,
    }


def _public_case(case):
    return {
        key: value
        for key, value in case.items()
        if key not in {"target_option", "baseline_probability"}
    }


def run_model(api_key, model, factory, cases):
    public_cases = [_public_case(case) for case in cases]
    prompt = (
        "You are a forecasting model. You receive public action-observation "
        "histories from a hidden local environment and must predict the next "
        "observation after the listed action. Each case contains its own "
        "exhaustive options. Return exactly one probability vector per case through "
        "submit_predictions. Probabilities must be non-negative and in the "
        "same order as options; they may be normalized by the evaluator. Do "
        "not use hidden state, future observations, or prose.\n\n"
        + json.dumps({"cases": public_cases}, ensure_ascii=False)
    )
    try:
        predictions, latency = _request(api_key, model, prompt)
        result = _score_predictions(predictions, cases)
        result.update({"model": model, "api_calls": 1, "latency_ms": round(latency, 2)})
        return result
    except urllib.error.HTTPError as exc:
        return {
            "model": model,
            "api_calls": 1,
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "http_status": exc.code,
        }
    except Exception as exc:
        return {
            "model": model,
            "api_calls": 1,
            "status": "unavailable",
            "error_type": type(exc).__name__,
        }


def run_model_individual(api_key, model, factory, cases):
    """Use one small request per case to avoid batch gateway timeouts."""
    aggregate = {
        "model": model,
        "api_calls": 0,
        "cases": len(cases),
        "valid_predictions": 0,
        "invalid_predictions": 0,
        "unavailable": 0,
        "http_statuses": {},
        "latency_ms": 0.0,
        "_losses": [],
        "_correct": [],
        "_baseline_losses": [],
    }
    for case in cases:
        result = run_model(api_key, model, factory, [case])
        aggregate["api_calls"] += result.get("api_calls", 0)
        aggregate["latency_ms"] += result.get("latency_ms", 0.0)
        if result.get("status") == "unavailable":
            aggregate["unavailable"] += 1
            status = str(result.get("http_status", "other"))
            aggregate["http_statuses"][status] = (
                aggregate["http_statuses"].get(status, 0) + 1
            )
            continue
        aggregate["valid_predictions"] += result["valid_predictions"]
        aggregate["invalid_predictions"] += result["invalid_predictions"]
        if result["log_loss"] is not None:
            aggregate["_losses"].append(result["log_loss"])
            aggregate["_baseline_losses"].append(
                -math.log(max(case["baseline_probability"], 1e-12))
            )
        if result["top1_accuracy"] is not None:
            aggregate["_correct"].append(result["top1_accuracy"])
    aggregate["status"] = (
        "completed"
        if aggregate["unavailable"] == 0 and aggregate["invalid_predictions"] == 0
        else "partial"
        if aggregate["valid_predictions"] > 0
        else "unavailable"
    )
    aggregate["log_loss"] = (
        sum(aggregate["_losses"]) / len(aggregate["_losses"])
        if aggregate["_losses"]
        else None
    )
    aggregate["top1_accuracy"] = (
        sum(aggregate["_correct"]) / len(aggregate["_correct"])
        if aggregate["_correct"]
        else None
    )
    aggregate["smoothed_history_log_loss_on_valid"] = (
        sum(aggregate["_baseline_losses"]) / len(aggregate["_baseline_losses"])
        if aggregate["_baseline_losses"]
        else None
    )
    aggregate["latency_ms"] = round(aggregate["latency_ms"], 2)
    del aggregate["_losses"]
    del aggregate["_correct"]
    del aggregate["_baseline_losses"]
    return aggregate


def run():
    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    case_limit = int(os.environ.get("LIVE_CASES_PER_WORLD", "2"))
    results = []
    for name, factory in (
        ("relational", RelationalWorld),
        ("numeric_dynamics", NumericDynamicsWorld),
        ("protocol", ProtocolWorld),
    ):
        cases = _make_cases(factory)[:case_limit]
        baseline_losses = [-math.log(max(case["baseline_probability"], 1e-12)) for case in cases]
        world_result = {
            "world": name,
            "cases": len(cases),
            "max_options_per_case": max(case["option_count"] for case in cases),
            "smoothed_history_log_loss": sum(baseline_losses) / len(baseline_losses),
        }
        for model in MODELS:
            world_result[model] = run_model_individual(
                api_key, model, factory, cases
            )
        results.append(world_result)
    return {
        "mode": "live_model_public_history_prediction",
        "models": MODELS,
        "worlds": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))