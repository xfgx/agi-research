"""Paired post-training evaluator for an Adaption PEFT checkpoint.

This evaluator is intentionally fail-closed: it refuses to report a capability
score unless the exact base model can be loaded and the adapter is attached.
It never reads hidden world state and never persists provider/model text.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_json_action(text: str) -> dict[str, str] | None:
    match = re.search(r"\{[^{}]*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and isinstance(value.get("name"), str) and isinstance(value.get("argument"), str):
        return {"name": value["name"], "argument": value["argument"]}
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--base-model", default="togethercomputer/Qwen3.5-4B")
    parser.add_argument("--out", default="artifacts/adaption_post_training_eval.json")
    args = parser.parse_args()
    result = {
        "mode": "local_peft_heldout",
        "adapter": args.adapter,
        "base_model": args.base_model,
        "status": "blocked",
        "reason": None,
        "calls": 0,
        "valid_json": 0,
        "exact_target": 0,
        "raw_model_outputs_saved": False,
        "hidden_state_access": False,
    }
    try:
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:
        result["reason"] = f"missing_runtime:{type(exc).__name__}"
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, sort_keys=True))
        return
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype="auto",
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base, args.adapter)
        model.eval()
    except Exception as exc:
        result["reason"] = f"base_or_adapter_load_failed:{type(exc).__name__}"
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, sort_keys=True))
        return

    # The load gate passed. The actual held-out case construction is kept in a
    # separate benchmark so this script cannot silently change the task split.
    result["status"] = "loaded_but_not_scored"
    result["reason"] = "attach_to_paired_heldout_benchmark_before_claim"
    del model, base, tokenizer, torch
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
