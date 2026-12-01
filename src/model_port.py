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
import threading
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


# --- Stage 3b: budget/accounting wrappers + an offline skill-writing stand-in ---

class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetedModel:
    """Counts calls and hard-stops at max_calls (bounded live runs)."""
    inner: object
    max_calls: int | None = None
    calls: int = 0

    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def generate(self, instructions: str, messages: list[Message]) -> str:
        with self.lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"model-call budget of {self.max_calls} exhausted")
            self.calls += 1
        return self.inner.generate(instructions, messages)


_LC = r'''import re
P = re.compile(r"How many times does the letter '(.)' appear in '([^']*)'")
def applies(task):
    return bool(P.search(task))
def solve(task):
    ch, w = P.search(task).groups()
    return str(w.count(ch))
'''
_LC_BUGGY = r'''import re
def applies(task):
    return "How many times does the letter" in task
def solve(task):
    ch = re.search(r"letter '(.)'", task).group(1)
    return str(task.count(ch))
'''
_REV = r'''import re
P = re.compile(r"Reverse the string '([^']*)'")
def applies(task):
    return bool(P.search(task))
def solve(task):
    return P.search(task).group(1)[::-1]
'''
_SORT_BUGGY = r'''import re
def applies(task):
    return task.startswith("Sort these numbers in ascending order:")
def solve(task):
    xs = re.findall(r"\d+", task)
    return ", ".join(sorted(xs))
'''
_SORT = r'''import re
def applies(task):
    return task.startswith("Sort these numbers in ascending order:")
def solve(task):
    xs = [int(x) for x in re.findall(r"\d+", task)]
    return ", ".join(str(x) for x in sorted(xs))
'''
_BIN_BROAD = r'''import re
def applies(task):
    return bool(re.search(r"\d+", task))
def solve(task):
    return format(int(re.search(r"\d+", task).group(0)), "b")
'''
_BIN = r'''import re
P = re.compile(r"Convert (\d+) to binary")
def applies(task):
    return bool(P.search(task))
def solve(task):
    return format(int(P.search(task).group(1)), "b")
'''


@dataclass
class MockLearnerModel:
    """Offline stand-in for a base model that can write skill programs.

    Solving: delegates to MockModel (only arithmetic/QA work). Skill writing:
    returns scripted candidates per family, deliberately including buggy,
    over-broad and overfitted programs, so the Learner's checks and gates are
    exercised. It knows nothing about 'digit_sum' beyond memorizing the shown
    examples, so that family must NOT be learned. This tests the *mechanism*
    (generate -> verify -> gate -> persist), not intelligence; real capability
    gains must be measured with a real model (AdaptionModel).
    """
    solver: MockModel = field(default_factory=MockModel)
    scripts: dict = field(default_factory=lambda: {
        "letter_count": [_LC_BUGGY, _LC],
        "reverse_string": [_REV],
        "sort_numbers": [_SORT_BUGGY, _SORT],
        "to_binary": [_BIN_BROAD, _BIN],
    })

    def generate(self, instructions: str, messages: list[Message]) -> str:
        if not instructions.startswith("You write small, general Python programs"):
            return self.solver.generate(instructions, messages)
        first = messages[0]["content"]
        fam = re.search(r"Family: (\w+)", first).group(1)
        attempt = sum(1 for m in messages if m["role"] == "assistant")
        if fam == "digit_sum" and attempt == 0:
            pairs = re.findall(r"task: '(.*?)'\n  answer: '(.*?)'", first)
            table = {t: a for t, a in pairs}
            return ("```python\nTABLE = %r\ndef applies(task):\n    return 'sum of the digits' in task\n"
                    "def solve(task):\n    return TABLE.get(task, '0')\n```" % table)
        cands = self.scripts.get(fam, [])
        if attempt < len(cands):
            return "```python\n" + cands[attempt] + "```"
        return "I don't know how to write a program for this family."
