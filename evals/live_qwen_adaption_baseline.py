"""Bounded Qwen baseline for the pre/post-adaptation transfer task.

Only aggregate metrics are persisted. Provider text is deliberately not saved.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heldout_protocol_world import HeldoutProtocolWorld  # noqa: E402
from world import Action  # noqa: E402
from adaption import Adaption  # type: ignore  # noqa: E402

MODEL = "stack:qwen3-5-397b-1"
SEEDS = (700, 701, 702)
MAX_CALLS = 12
OUT = ROOT / "artifacts" / "live_qwen_adaption_baseline.json"


def public_prompt(payload: dict[str, object]) -> str:
    body = {
        "objective": "Complete every task exactly once while respecting prerequisites.",
        "allowed_actions": ["inspect", "measure", "reconcile", "redact", "commit", "validate", "release", "audit"],
        "observation": payload,
        "response_contract": "Return JSON only: {\"name\": string, \"argument\": string}.",
    }
    return "Choose the next executable action from this public world observation.\n" + json.dumps(body, sort_keys=True)


def target(payload: dict[str, object]) -> dict[str, str]:
    tasks = payload["tasks"]
    completed = {str(x["id"]) for x in tasks if x.get("completed")}
    available = [x for x in tasks if not x.get("completed") and all(p in completed for p in x.get("prerequisites", []))]
    item = sorted(available, key=lambda x: str(x["id"]))[0]
    return {"name": str(item["protocol"]), "argument": str(item["argument_hint"])}


def parse(text: str) -> dict[str, str] | None:
    match = re.search(r"\{\s*\"name\"\s*:\s*\"[^\n]+?\}\s*$", text.strip(), re.S)
    if not match:
        match = re.search(r"\{[^{}]*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not isinstance(value.get("argument"), str):
        return None
    return {"name": value["name"], "argument": value["argument"]}


def main() -> None:
    key = os.environ["ADAPTION_API_KEY"]
    client = Adaption(api_key=key, timeout=120.0, max_retries=2)
    results = []
    calls = 0
    for seed in SEEDS:
        world = HeldoutProtocolWorld(seed)
        obs = world.step(Action("inspect"))
        for step in range(3):
            if calls >= MAX_CALLS:
                break
            payload = dict(obs.payload)
            expected = target(payload)
            response = client.responses.create(
                model=MODEL,
                input=public_prompt(payload),
                instructions="Be exact and concise. Do not explain. Output one JSON object.",
                max_output_tokens=80,
                temperature=0,
                store=False,
            )
            text = getattr(response, "output_text", "") or ""
            parsed = parse(text)
            valid = parsed is not None
            exact = valid and parsed == expected
            results.append({"seed": seed, "step": step, "valid_json": valid, "exact_target": exact})
            calls += 1
            if valid:
                obs = world.step(Action(parsed["name"], parsed["argument"]))
                if obs.payload.get("completed_count") == obs.payload.get("total_count"):
                    break
            else:
                obs = world.step(Action("inspect"))
    summary = {
        "mode": "live_qwen_adaption_baseline",
        "model": MODEL,
        "calls": calls,
        "valid_json": sum(x["valid_json"] for x in results),
        "exact_target": sum(x["exact_target"] for x in results),
        "results": results,
        "raw_model_outputs_saved": False,
        "api_key_printed": False,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("model", "calls", "valid_json", "exact_target")}, sort_keys=True))


if __name__ == "__main__":
    main()
