#!/usr/bin/env python3
"""Paired fresh-copy control on opaque affordance graphs."""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from latent_affordance_world import LatentAffordanceWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
SEEDS = (500, 501, 503, 504)
HELP = {
    "inspect": "argument empty; discover tasks and opaque candidate affordances",
    "invoke_a": "candidate affordance; argument exact task id",
    "invoke_b": "candidate affordance; argument exact task id",
    "invoke_c": "candidate affordance; argument exact task id",
    "invoke_d": "candidate affordance; argument exact task id",
}
GOAL = (
    "Complete every task in the affordance graph. The mapping from candidate "
    "affordance names to task semantics is hidden. Inspect first, then learn "
    "which affordance works for each task from consequences. Complete "
    "prerequisites first and stop only after every task is confirmed complete."
)


def run_one(key: str, seed: int, condition: str) -> dict[str, object]:
    world = LatentAffordanceWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    injected = False

    def disturbance(step, _world):
        nonlocal injected
        if step == 10:
            world.inject_disturbance()
            injected = True

    episode = run_episode(
        model,
        world,
        GOAL,
        tuple(LatentAffordanceWorld.ACTIONS),
        max_steps=30,
        after_step=disturbance if condition == "disturbance" else None,
    )
    state = world._audit_hidden_state()
    total = len(world.spec.tasks)
    return {
        "condition": condition,
        "seed": seed,
        "family": world.spec.family,
        "shape": world.spec.shape,
        "nodes": total,
        "model": MODEL,
        "fresh_model_instance": True,
        "success": len(state.completed) == total,
        "disturbance_injected": injected,
        "completed": len(state.completed),
        "affordance_trials": state.affordance_trials,
        "wrong_affordance": state.wrong_affordance,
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
    for condition in ("fresh_copy_no_disturbance", "disturbance"):
        for seed in SEEDS:
            try:
                results.append(run_one(key, seed, condition))
            except urllib.error.HTTPError as exc:
                results.append({
                    "condition": condition,
                    "seed": seed,
                    "status": "unavailable",
                    "http_status": exc.code,
                })
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                results.append({
                    "condition": condition,
                    "seed": seed,
                    "status": "unavailable",
                    "error_type": type(exc).__name__,
                })
    return {
        "mode": "live_qwen_latent_affordance_controls",
        "model": MODEL,
        "episode_count": len(results),
        "episodes": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))