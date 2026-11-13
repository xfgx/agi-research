"""
Thin client around the Adaption API for the AGI research harness.

The API key is read from the environment (ADAPTION_API_KEY), loaded from a
local, gitignored .env. It is never hard-coded and never committed.
Docs: https://docs.adaptionlabs.ai/
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _load_env() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
    except Exception:
        # dotenv is optional; env vars may come from the shell/CI secret store.
        pass


@dataclass
class ModelConfig:
    model: str = os.getenv("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")


def get_client():
    """Return an authenticated Adaption client.

    Raises a clear error if the key is missing rather than failing deep inside
    an HTTP call. Never log or print the key.
    """
    _load_env()
    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ADAPTION_API_KEY is not set. Copy .env.example to .env and fill it in, "
            "or export the variable in your shell/CI secret store."
        )
    from adaption import Adaption  # imported lazily so the module loads without the SDK
    return Adaption(api_key=api_key)


def complete(prompt: str, cfg: ModelConfig | None = None) -> str:
    """One-shot completion through the base model."""
    cfg = cfg or ModelConfig()
    client = get_client()
    response = client.responses.create(model=cfg.model, input=prompt)
    return response.output_text


if __name__ == "__main__":
    # Smoke test. Requires a valid key in the environment and network access.
    print(complete("Hello"))
