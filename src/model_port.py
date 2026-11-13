"""
Model port: a model-agnostic interface so the agent loop does not depend on any
one provider. Two implementations:

- AdaptionModel  -> real Adaption Responses API (reads ADAPTION_API_KEY from env)
- MockModel      -> deterministic, offline; follows the ReAct text protocol so
                    the agent loop and evals run with no network and no key.

The agent speaks a tiny text protocol (see agent.py): the model emits either
    ACTION: <tool> <json-args>
or
    FINAL: <answer>
This keeps Stage 0 provider-agnostic and testable.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol


Message = dict  # {"role": "user"|"assistant"|"system", "content": str}


class ModelPort(Protocol):
    def generate(self, instructions: str, messages: list[Message]) -> str: ...


@dataclass
class AdaptionModel:
    """Real base model via the Adaption Responses API.

    The Adaption SDK reads ADAPTION_API_KEY from the environment automatically;
    we validate it is present to fail with a clear message. The key is never
    logged.
    """
    model: str = field(default_factory=lambda: os.getenv("ADAPTION_MODEL", "deepseek-v4-flash"))

    def generate(self, instructions: str, messages: list[Message]) -> str:
        if not os.environ.get("ADAPTION_API_KEY"):
            raise RuntimeError(
                "ADAPTION_API_KEY is not set. Put it in .env (gitignored) or your "
                "shell/CI secret store before using AdaptionModel."
            )
        from adaption import Adaption  # lazy import; SDK optional for offline use

        client = Adaption()  # reads ADAPTION_API_KEY
        response = client.responses.create(
            model=self.model,
            instructions=instructions,
            input=messages,
        )
        return response.output_text


@dataclass
class MockModel:
    """Deterministic offline stand-in that follows the ReAct protocol.

    It inspects the latest task text, and if it sees an arithmetic expression it
    calls the calculator tool once, then returns the tool result as the final
    answer. Otherwise it echoes a canned reply. Enough to exercise the agent
    loop, the safety gate, and the eval harness without a network.
    """
    _arith = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[-+*/]\s*-?\d+(?:\.\d+)?)+")

    def generate(self, instructions: str, messages: list[Message]) -> str:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        obs = next(
            (m["content"] for m in reversed(messages)
             if m["role"] == "user" and m["content"].startswith("OBSERVATION:")),
            None,
        )
        if obs is not None:
            return "FINAL: " + obs[len("OBSERVATION:"):].strip()

        m = self._arith.search(last_user.replace("\u00d7", "*").replace("\u00f7", "/"))
        if m:
            return 'ACTION: calculator {"expression": "%s"}' % m.group(0).replace(" ", "")
        if "capital of france" in last_user.lower():
            return "FINAL: Paris"
        return "FINAL: I don't know."
