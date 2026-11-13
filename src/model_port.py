"""
Model port: a model-agnostic interface so the agent loop does not depend on any
one provider.

- AdaptionModel   -> real Adaption Responses API (reads ADAPTION_API_KEY from env)
- MockModel       -> deterministic, offline; follows the ReAct text protocol
- FlakyMockModel  -> deliberately wrong on arithmetic, to measure Critic recovery

The agent speaks a tiny text protocol (see agent.py): the model emits either
    ACTION: <tool> <json-args>
or
    FINAL: <answer>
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
    """Real base model via the Adaption Responses API. The SDK reads
    ADAPTION_API_KEY from the environment; we validate it is present. The key
    is never logged.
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
    """Deterministic offline stand-in that follows the ReAct protocol."""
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


@dataclass
class FlakyMockModel:
    """Like MockModel, but deliberately returns a WRONG final on arithmetic
    tasks (off-by-one) to simulate a model that makes confident errors. Used
    only to measure the Critic's error-recovery rate in Stage 1 evals.
    """
    def generate(self, instructions: str, messages: list[Message]) -> str:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        m = MockModel._arith.search(last_user.replace("\u00d7", "*").replace("\u00f7", "/"))
        if m:
            import ast as _ast
            try:
                val = _ast.literal_eval(m.group(0).replace(" ", "")) if False else None
            except Exception:
                val = None
            # independent simple eval for the wrong-by-one simulation
            try:
                node = _ast.parse(m.group(0).replace(" ", ""), mode="eval")
                import operator as _op
                ops = {_ast.Add: _op.add, _ast.Sub: _op.sub, _ast.Mult: _op.mul,
                       _ast.Div: _op.truediv}
                def ev(n):
                    if isinstance(n, _ast.Constant):
                        return n.value
                    if isinstance(n, _ast.BinOp):
                        return ops[type(n.op)](ev(n.left), ev(n.right))
                    raise ValueError
                val = ev(node.body)
                wrong = int(val) + 1 if isinstance(val, (int, float)) else val
                return f"FINAL: {wrong}"
            except Exception:
                return "FINAL: 0"
        if "capital of france" in last_user.lower():
            return "FINAL: Paris"
        return "FINAL: I don't know."
