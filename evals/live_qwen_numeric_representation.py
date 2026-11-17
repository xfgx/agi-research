#!/usr/bin/env python3
"""Qwen proposal test for a new numeric semantic representation node."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from representation_discovery import (  # noqa: E402
    ConceptExpr,
    ProbeTrace,
    collect_numeric_composed_trace,
    parse_concept,
)

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"


def _traces(family: str) -> tuple[ProbeTrace, ...]:
    return tuple(
        collect_numeric_composed_trace(family, event, magnitude)
        for event, magnitude in (
            ("background", 0.0), ("background", 1.0),
            ("intervention", 0.0), ("intervention", 1.0),
        )
    )


def _analog_traces() -> tuple[ProbeTrace, ...]:
    return tuple(
        collect_numeric_composed_trace("composed_analog", event, magnitude)
        for event in ("background", "intervention")
        for magnitude in (-1.0, 1.0, 3.0)
    )


def _request(key: str) -> tuple[dict[str, object], float]:
    training = [
        {
            "probe_observation": dict(trace.probe),
            "candidate_outcomes": list(trace.candidate_outcomes),
        }
        for trace in _traces("composed_sensor")
    ]
    prompt = (
        "Infer a transferable causal variable from public intervention traces. "
        "The correct variable requires composing an event predicate with a "
        "numeric threshold predicate. The held-out family renames the numeric "
        "field, so do not depend on a concrete field name. Return one "
        "data-only expression and the valid probe action. Do not use hidden "
        "state, prose, or code.\n\n"
        "The verifier accepts this typed expression contract: "
        "event_is(probe, 'VALUE'), last_number_gt(probe, NUMBER), "
        "last_boolean_value(probe), and(EXPR, EXPR), or(EXPR, EXPR), "
        "not(EXPR). Infer the event value and threshold from the traces; "
        "the verifier does not provide the answer. Unsupported syntax is "
        "rejected.\n"
        "Allowed probe actions: pull_test, wait.\n"
        "Training traces:\n" + json.dumps(training, sort_keys=True)
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_numeric_representation_proposal",
            "description": "Submit one safe numeric causal representation proposal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "probe_action": {
                        "type": "string",
                        "enum": ["pull_test", "wait"],
                    },
                    "concept": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "maxLength": 64},
                            "expression": {"type": "string", "maxLength": 256},
                            "true_candidate": {"type": "integer", "enum": [0, 1]},
                        },
                        "required": ["name", "expression", "true_candidate"],
                        "additionalProperties": False,
                    },
                },
                "required": ["probe_action", "concept"],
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
        proposal = json.loads(arguments)
        if isinstance(proposal, dict):
            return proposal, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no numeric proposal")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    try:
        proposal, latency = _request(key)
        concept_data = proposal["concept"]
        concept = parse_concept(concept_data["expression"])
        training = _traces("composed_sensor")
        transfer = (
            _traces("composed_meter")
            + _traces("composed_protocol")
            + _analog_traces()
        )
        def accuracy(traces: tuple[ProbeTrace, ...]) -> int:
            return sum(
                trace.candidate_outcomes[
                    concept_data["true_candidate"]
                    if concept.evaluate(trace.probe)
                    else 1 - concept_data["true_candidate"]
                ]
                for trace in traces
            )
        ambiguous = {"event": "intervention", "left": 1.0, "right": 0.0}
        try:
            concept.evaluate(ambiguous)
        except ValueError:
            ambiguous_abstained = True
        else:
            ambiguous_abstained = False
        return {
            "mode": "live_qwen_numeric_representation",
            "model": MODEL,
            "protocol": "typed_numeric_expression_contract_v1",
            "status": "completed",
            "api_calls": 1,
            "probe_action_valid": proposal.get("probe_action") == "pull_test",
            "expression": concept.render(),
            "expression_complexity": concept.complexity,
            "numeric_composition_required": concept.complexity >= 2,
            "training_correct": accuracy(training),
            "training_total": len(training),
            "transfer_correct": accuracy(transfer),
            "transfer_families": [
                "composed_meter", "composed_protocol", "composed_analog",
            ],
            "transfer_total": len(transfer),
            "ambiguous_numeric_abstained": ambiguous_abstained,
            "latency_ms": round(latency, 2),
        }
    except urllib.error.HTTPError as exc:
        return {
            "mode": "live_qwen_numeric_representation",
            "model": MODEL,
            "protocol": "typed_numeric_expression_contract_v1",
            "status": "unavailable",
            "api_calls": 1,
            "http_status": exc.code,
        }
    except (TimeoutError, OSError) as exc:
        return {
            "mode": "live_qwen_numeric_representation",
            "model": MODEL,
            "protocol": "typed_numeric_expression_contract_v1",
            "status": "unavailable",
            "api_calls": 1,
            "error_type": type(exc).__name__,
        }
    except (ValueError, json.JSONDecodeError) as exc:
        return {
            "mode": "live_qwen_numeric_representation",
            "model": MODEL,
            "protocol": "typed_numeric_expression_contract_v1",
            "status": "invalid_model_response",
            "api_calls": 1,
            "error_type": type(exc).__name__,
        }


if __name__ == "__main__":
    print(json.dumps({
        **run(),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }, indent=2, sort_keys=True))