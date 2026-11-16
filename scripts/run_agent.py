#!/usr/bin/env python3
"""Run the user-facing autonomous session against Adaption.

The key is read only from ADAPTION_API_KEY and never included in output.
The agent's final answer and aggregate action trace are the only output.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_service import AutonomousAgent, JsonSessionStore
from adaptive_modules import ModuleRouter
from self_generated_modules import ModuleLibrary


class AdaptionTextModel:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise ValueError("ADAPTION_API_KEY is not set")
        self.api_key, self.model = api_key, model

    @staticmethod
    def _text(payload: dict) -> str:
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                return item["text"]
            for content in item.get("content", []):
                if isinstance(content, dict) and isinstance(content.get("text"), str):
                    return content["text"]
        raise ValueError("response has no text output")

    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str:
        body = {"model": self.model, "input": instructions + "\n" + json.dumps(messages, ensure_ascii=False), "store": False}
        request = urllib.request.Request(
            "https://api.prod.adaptionlabs.ai/api/v1/responses",
            data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return self._text(json.loads(response.read()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("goal")
    parser.add_argument("--model", default=os.getenv("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"))
    parser.add_argument("--session", default="default")
    parser.add_argument("--state", default=".agent-state.json")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--router-temperature", type=float, default=0.0)
    parser.add_argument("--router-seed", type=int, default=0)
    parser.add_argument("--module-library", default=None)
    args = parser.parse_args()
    agent = AutonomousAgent(
        AdaptionTextModel(os.getenv("ADAPTION_API_KEY", ""), args.model),
        JsonSessionStore(args.state),
        args.session,
        args.workspace,
        max_steps=args.max_steps,
        router=ModuleRouter(temperature=args.router_temperature, seed=args.router_seed),
        module_library=ModuleLibrary(args.module_library) if args.module_library else None,
    )
    result = agent.run(args.goal)
    print(json.dumps({
        "status": result.status,
        "answer": result.answer,
        "actions": result.actions,
        "reason": result.reason,
        "active_modules": result.active_modules,
        "routing_temperature": result.routing_temperature,
        "generated_candidate": result.generated_candidate,
    }, ensure_ascii=False))
    return 0 if result.status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
