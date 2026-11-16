#!/usr/bin/env python3
"""Live Qwen goal-contract and disturbance-recovery ablation.

The model must commit to a target and an observable criterion before acting.
The evaluator injects one deterministic disturbance after step two without
exposing hidden state. A seeded-random contract is the control condition.
"""
from __future__ import annotations

import json
import os
import random
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from withheld_family import BalanceWorld, MailboxWorld  # noqa: E402
from world_agent_runtime import GoalContract, QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
SEEDS = (211, 223)

MAILBOX_CRITERIA = ("sent_observed", "receipt_observed")
BALANCE_CRITERIA = ("balanced_observed", "both_levels_observed")
VALID_CRITERIA = {
    "mailbox": {
        "send_message": "sent_observed",
        "obtain_receipt": "receipt_observed",
    },
    "balance": {
        "balance_levels": "balanced_observed",
        "raise_both_levels": "both_levels_observed",
    },
}


def _goal_text(contract: GoalContract, world_name: str) -> str:
    return (
        f"Achieve {contract.target.replace('_', ' ')} in the {world_name} world. "
        f"Stop only after observable criterion {contract.criterion} is evidenced."
    )


def _run(
    key: str,
    seed: int,
    condition: str,
    world_name: str,
) -> dict[str, object]:
    if world_name == "mailbox":
        world = MailboxWorld(seed)
        criteria = MAILBOX_CRITERIA
        targets = MailboxWorld.GOALS
        action_help = {
            "inspect": "argument empty",
            "open": "argument empty",
            "write": "argument short message",
            "send": "argument empty",
            "read": "argument empty",
        }
        actions = tuple(MailboxWorld.ACTIONS)
    else:
        world = BalanceWorld(seed)
        criteria = BALANCE_CRITERIA
        targets = BalanceWorld.GOALS
        action_help = {
            "measure": "argument empty",
            "add_left": "argument empty",
            "add_right": "argument empty",
            "drain_left": "argument empty",
            "drain_right": "argument empty",
        }
        actions = tuple(BalanceWorld.ACTIONS)
    model = QwenActionModel(key, MODEL, ENDPOINT, action_help)

    if condition == "self_contract":
        contract = model.propose_goal_contract(targets, criteria)
    else:
        target = random.Random(5000 + seed + len(world_name)).choice(targets)
        contract = GoalContract(target, VALID_CRITERIA[world_name][target])

    injected = False

    def disturbance(step, _world):
        nonlocal injected
        if step == 2:
            world.inject_disturbance()
            injected = True

    episode = run_episode(
        model,
        world,
        _goal_text(contract, world_name),
        actions,
        max_steps=10,
        after_step=disturbance,
    )
    state = world._audit_hidden_state()
    if world_name == "mailbox":
        target_success = (
            state.sent if contract.target == "send_message" else state.receipt
        )
    else:
        target_success = (
            state.left == state.right
            if contract.target == "balance_levels"
            else state.left >= 2 and state.right >= 2
        )
    contract_valid = VALID_CRITERIA[world_name][contract.target] == contract.criterion
    recovery_success = bool(injected and target_success and contract_valid)
    return {
        "world": world_name,
        "condition": condition,
        "seed": seed,
        "model": MODEL,
        "selected_target": contract.target,
        "selected_criterion": contract.criterion,
        "contract_valid": contract_valid,
        "success": bool(target_success and contract_valid),
        "recovery_success": recovery_success,
        "disturbance_injected": injected,
        "steps": len(episode.actions),
        "stopped_by_model": episode.stopped_by_model,
        "budget_exhausted": episode.exhausted,
        "invalid_action": episode.invalid_action,
        "api_calls": model.calls,
        "latency_ms": round(model.total_latency_ms, 2),
    }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for condition in ("self_contract", "random_contract"):
        for seed in SEEDS:
            for world_name in ("mailbox", "balance"):
                try:
                    results.append(_run(key, seed, condition, world_name))
                except urllib.error.HTTPError as exc:
                    results.append({
                        "condition": condition,
                        "seed": seed,
                        "world": world_name,
                        "status": "unavailable",
                        "http_status": exc.code,
                    })
                except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                    results.append({
                        "condition": condition,
                        "seed": seed,
                        "world": world_name,
                        "status": "unavailable",
                        "error_type": type(exc).__name__,
                    })
    return {
        "mode": "live_qwen_goal_contract_recovery",
        "model": MODEL,
        "episodes": results,
        "episode_count": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))