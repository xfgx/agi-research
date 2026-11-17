#!/usr/bin/env python3
"""Qwen proposal test for a transferable causal representation.

Qwen sees only public probe traces from one surface family and proposes a
generic concept plus a distinguishing intervention.  The local verifier then
tests the proposal on a different family with renamed actions and payload
fields.  The proposal is data-only and never executes model-authored code.
"""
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

from representation_discovery import ConceptExpr, collect_trace  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"


def _training_payload() -> list[dict[str, object]]:
    return [
        {
            "probe_observation": dict(trace.probe),
            "candidate_outcomes": list(trace.candidate_outcomes),
        }
        for trace in (
            collect_trace("door", False),
            collect_trace("door", True),
            collect_trace("door", False),
            collect_trace("door", True),
        )
    ]


def _request(key: str) -> tuple[dict[str, object], float]:
    prompt = (
        "Infer a transferable causal variable from public intervention traces. "
        "The initial surface observation is identical across hidden regimes. "
        "Choose the intervention that distinguishes the regimes and propose a "
        "generic data-only concept that must transfer to a new network family "
        "when action names and boolean field names are renamed. Do not use hidden state, prose, or "
        "code. Return exactly one proposal.\n\n"
        "Allowed probe actions: pull_test, wait.\n"
        "Propose a safe generic expression without depending on a concrete "
        "world or field name. Unsupported expressions will be rejected by an "
        "independent verifier.\n"
        "Training probe traces:\n"
        + json.dumps(_training_payload(), sort_keys=True)
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_representation_proposal",
            "description": "Submit one safe causal representation proposal.",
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
                            "expression": {
                                "type": "object",
                                "properties": {
                                    "op": {
                                        "type": "string",
                                        "maxLength": 64,
                                    },
                                    "field": {"type": "string", "maxLength": 64},
                                },
                                "required": ["op", "field"],
                                "additionalProperties": False,
                            },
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
    raise ValueError("provider returned no representation proposal")


def _concept(proposal: dict[str, object]) -> ConceptExpr:
    raw = proposal["concept"]
    expression = raw["expression"]
    if expression["op"] == "last_boolean_value":
        return ConceptExpr("any_boolean")
    return ConceptExpr("boolean_field", expression["field"])


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    try:
        proposal, latency = _request(key)
        concept = _concept(proposal)
        concept_data = proposal["concept"]
        training = tuple(
            collect_trace("door", regime)
            for regime in (False, True, False, True)
        )
        transfer = tuple(
            collect_trace("network", regime)
            for regime in (False, True, False, True)
        )
        training_correct = sum(
            trace.candidate_outcomes[
                concept_data["true_candidate"]
                if concept.evaluate(trace.probe)
                else 1 - concept_data["true_candidate"]
            ]
            for trace in training
        )
        transfer_correct = sum(
            trace.candidate_outcomes[
                concept_data["true_candidate"]
                if concept.evaluate(trace.probe)
                else 1 - concept_data["true_candidate"]
            ]
            for trace in transfer
        )
        adversarial = tuple(
            collect_trace("noisy_network", regime)
            for regime in (False, True, False, True)
        )
        adversarial_abstained = 0
        for trace in adversarial:
            try:
                concept.evaluate(trace.probe)
            except ValueError:
                adversarial_abstained += 1
        return {
            "mode": "live_qwen_representation_discovery",
            "model": MODEL,
            "status": "completed",
            "api_calls": 1,
            "probe_action_valid": proposal.get("probe_action") == "pull_test",
            "expression": concept.render(),
            "proposal_name_length": len(str(concept_data.get("name", ""))),
            "training_correct": training_correct,
            "training_total": len(training),
            "transfer_correct": transfer_correct,
            "transfer_total": len(transfer),
            "adversarial_abstained": adversarial_abstained,
            "adversarial_total": len(adversarial),
            "fixed_representation_transfer_accuracy": 0.5,
            "latency_ms": round(latency, 2),
        }
    except urllib.error.HTTPError as exc:
        return {
            "mode": "live_qwen_representation_discovery",
            "model": MODEL,
            "status": "unavailable",
            "api_calls": 1,
            "http_status": exc.code,
        }
    except (TimeoutError, OSError) as exc:
        return {
            "mode": "live_qwen_representation_discovery",
            "model": MODEL,
            "status": "unavailable",
            "api_calls": 1,
            "error_type": type(exc).__name__,
        }
    except (ValueError, json.JSONDecodeError) as exc:
        return {
            "mode": "live_qwen_representation_discovery",
            "model": MODEL,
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