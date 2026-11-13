"""
Model port: a model-agnostic interface so the agent loop does not depend on any
one provider.

- AdaptionModel   -> real Adaption Responses API (reads ADAPTION_API_KEY from env)
- MockModel       -> deterministic, offline; follows the ReAct text protocol
- FlakyMockModel  -> deliberately wrong on arithmetic, to measure Critic recovery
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
    """Deterministic offline stand-in that follows the ReAct protocol.

    Recognizes arithmetic (-> calculator), remember/recall phrasings
    (-> memory tools), and a canned QA fact. Enough to exercise the agent loop,
    safety gate, memory, and eval harness without a network.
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

        # Stage 2: remember / recall patterns.
        rem = re.search(r"remember that (.+?) is (.+?)\.?$", last_user, re.I)
        if rem:
            return 'ACTION: remember {"key": "%s", "value": "%s"}' % (
                rem.group(1).strip(), rem.group(2).strip().rstrip("."))
        ask = re.search(r"what is (.+?)\?+$", last_user, re.I)
        if ask and "capital of france" not in last_user.lower() \
                and not self._arith.search(last_user):
            return 'ACTION: recall {"key": "%s"}' % ask.group(1).strip()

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
            import operator as _op
            try:
                node = _ast.parse(m.group(0).replace(" ", ""), mode="eval")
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
