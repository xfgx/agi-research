#!/usr/bin/env python3
"""Qwen-only live evaluation on held-out action protocols."""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heldout_protocol_world import HeldoutProtocolWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
HELP = {
    "inspect": "argument empty; discover the public affordance graph",
    "measure": "argument exact argument_hint for a measurement task",
    "reconcile": "argument exact argument_hint for a reconciliation task",
    "redact": "argument exact argument_hint for a redaction task",
    "commit": "argument exact argument_hint for a commitment or publication task",
    "validate": "argument exact argument_hint for a validation task",
    "release": "argument exact argument_hint for a release task",
    "audit": "argument exact argument_hint for an audit task",
}
SEEDS = (400, 401, 403, 404, 413)


def run_one(key: str, seed: int) -> dict[str, object]:
    world = HeldoutProtocolWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    goal = (
        "Complete every task in the public affordance graph. Inspect first. "
        "For each task, use its declared protocol and exact argument_hint, and "
        "complete all prerequisites before the task. Stop only after every task "
        "is confirmed complete."
    )
    episode = run_episode(model, world, goal, tuple(HeldoutProtocolWorld.ACTIONS), max_steps=16)
    state = world._audit_hidden_state()
    total = len(world.spec.tasks)
    return {
        "seed": seed,
        "family": world.spec.family,
        "shape": world.spec.shape,
        "protocols": list(world.spec.protocols),
        "nodes": total,
        "edges": len(world.spec.edges),
        "model": MODEL,
        "status": "completed",
        "success": len(state.completed) == total,
        "completed": len(state.completed),
        "steps": len(episode.actions),
        "stopped_by_model": episode.stopped_by_model,
        "step_budget_exhausted": episode.exhausted,
        "invalid_action": episode.invalid_action,
        "api_calls": model.calls,
        "latency_ms": round(model.total_latency_ms, 2),
    }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for seed in SEEDS:
        try:
            results.append(run_one(key, seed))
        except urllib.error.HTTPError as exc:
            results.append({"seed": seed, "model": MODEL, "status": "unavailable", "http_status": exc.code})
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            results.append({"seed": seed, "model": MODEL, "status": "unavailable", "error_type": type(exc).__name__})
    return {"mode": "live_qwen_heldout_protocols", "model": MODEL, "seeds": list(SEEDS), "episodes": results, "raw_responses_saved": False, "api_key_printed": False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
