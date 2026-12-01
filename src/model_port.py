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
    is never logged. A call that still fails after the SDK's retries returns an
    "ERROR: ..." string (scored as wrong) and is counted in `failures`, so one
    slow request cannot crash a long evaluation; report failures alongside scores.
    """
    model: str = field(default_factory=lambda: os.getenv("ADAPTION_MODEL", "deepseek-v4-flash"))
    timeout: float = field(default_factory=lambda: float(os.getenv("ADAPTION_TIMEOUT", "300")))
    max_output_tokens: int | None = field(
        default_factory=lambda: int(os.getenv("ADAPTION_MAX_OUTPUT_TOKENS", "0")) or None)
    incomplete: int = 0  # replies cut off by max_output_tokens
    failures: int = 0
    _client: object = field(default=None, repr=False)

    def generate(self, instructions: str, messages: list[Message]) -> str:
        if not os.environ.get("ADAPTION_API_KEY"):
            raise RuntimeError(
                "ADAPTION_API_KEY is not set. Put it in .env (gitignored) or your "
                "shell/CI secret store before using AdaptionModel."
            )
        import adaption  # lazy import; SDK optional for offline use

        if self._client is None:
            self._client = adaption.Adaption(timeout=self.timeout, max_retries=3)  # reads ADAPTION_API_KEY
        try:
            extra = {"max_output_tokens": self.max_output_tokens} if self.max_output_tokens else {}
            response = self._client.responses.create(
                model=self.model,
                instructions=instructions,
                input=messages,
                **extra,
            )
            if getattr(response, "status", None) == "incomplete":
                self.incomplete += 1
            return response.output_text
        except (adaption.APITimeoutError, adaption.APIConnectionError, adaption.InternalServerError) as e:
            self.failures += 1
            return f"ERROR: model call failed ({type(e).__name__})"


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


_FAM_DUP = '''def generate(rng, hard):
    s = "".join(rng.choice("abcdef") for _ in range(rng.randint(4, 9)))
    return "Reverse the string '%s'." % s, s[::-1]
'''
_FAM_CONST = '''def generate(rng, hard):
    return "What colour is the clear daytime sky?" + (" Be precise." if hard else ""), "blue"
'''
_FAM_RV = '''def generate(rng, hard):
    n = rng.randint(20, 40) if hard else rng.randint(4, 8)
    s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))
    out = "".join(c for c in s if c not in "aeiou")
    return "Remove all vowels from '%s' and reply with the remaining letters." % s, out
'''
_RV = r'''import re
P = re.compile(r"Remove all vowels from '([a-z]*)'")
def applies(task):
    return bool(P.search(task))
def solve(task):
    return "".join(c for c in P.search(task).group(1) if c not in "aeiou")
'''

_RB_SCRATCH = r'''import re
P = re.compile(r"Reverse the binary representation of (\d+)\.")
def applies(task):
    return bool(P.search(task))
def solve(task):
    return format(int(P.search(task).group(1)), "b")[::-1]
'''
_RB_COMPOSE = r'''import re
P = re.compile(r"Reverse the binary representation of (\d+)\.")
def applies(task):
    return bool(P.search(task))
def solve(task):
    b = call("to_binary", "Convert %s to binary." % P.search(task).group(1))
    return call("reverse_string", "Reverse the string '%s'." % b)
'''

_LEAN_OMEGA = r'''def applies(task):
    return task.startswith("Prove in Lean 4: theorem t (") and ": Int)" in task
def solve(task):
    return "by omega"
'''
_LEAN_MONO_NAIVE = r'''def applies(task):
    return task.startswith("Prove in Lean 4: theorem t (") and ": Nat)" in task
def solve(task):
    return "by omega"
'''
_LEAN_MONO = r'''import re
def applies(task):
    return task.startswith("Prove in Lean 4: theorem t (") and ": Nat)" in task
def solve(task):
    hyps = re.findall(r"\((h\d+) : \w+ ≤ \w+\)", task)
    term = hyps[0]
    for h in hyps[1:]:
        term = "Nat.mul_le_mul (%s) %s" % (term, h)
    lines = ["by", "  have hm := %s" % term]
    k = re.search(r": (\d+) \* ", task)
    if k:
        lines.append("  have hk := Nat.mul_le_mul_left %s hm" % k.group(1))
    lines.append("  try simp only [Nat.mul_assoc] at *")
    lines.append("  omega")
    return "\n".join(lines)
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
        "remove_vowels": [_RV],
        "lean_linear": [_LEAN_OMEGA],
        "lean_monotone": [_LEAN_MONO_NAIVE, _LEAN_MONO],
    })
    proposals: list = field(default_factory=lambda: [
        ("reverse_text", _FAM_DUP), ("sky_colour", _FAM_CONST), ("remove_vowels", _FAM_RV)])

    # Stage 5 mock paraphrase/route pairs (canonical phrase <-> paraphrase).
    rephrase: dict = field(default_factory=lambda: {
        "Reverse the string": "Please flip the character order of",
        "Sort these numbers in ascending order:": "Order from smallest to largest ->",
    })

    def generate(self, instructions: str, messages: list[Message]) -> str:
        if instructions.startswith("Solve the task. Then rate"):
            # Simulated overconfident model: answers like the solver, always 90% sure.
            out = self.solver.generate("", messages)
            if out.startswith("ACTION:"):   # one tool round-trip, as the agent would
                from agent import Agent
                out = "FINAL: " + str(Agent(model=self.solver).run(messages[-1]["content"]).answer)
            return f"ANSWER: {out.replace('FINAL:', '').strip()}\nCONFIDENCE: 90"
        if instructions.startswith("You improve the instructions of a request router"):
            return "You route user requests to verified skills.\n(mock variant: unchanged policy)"
        if instructions.startswith("Rewrite the following task"):
            t = messages[-1]["content"]
            for a, b in self.rephrase.items():
                t = t.replace(a, b)
            return t
        if instructions.startswith("You route user requests"):
            req = messages[-1]["content"].split("Request:\n", 1)[1]
            fams = {"Please flip": "reverse_string", "Order from smallest": "sort_numbers"}
            for a, b in self.rephrase.items():
                if b in req:
                    fam = next(f for k, f in fams.items() if b.startswith(k))
                    return f"FAMILY: {fam}\nTASK: {req.replace(b, a)}"
            return "NONE"
        if instructions.startswith("You design new practice task families"):
            k = sum(1 for m in messages if m["role"] == "assistant")
            if k >= len(self.proposals):
                return "I have no more ideas."
            name, code = self.proposals[k]
            return f"NAME: {name}\nDESCRIPTION: scripted mock proposal\n```python\n{code}```"
        if not instructions.startswith("You write small, general Python programs"):
            # Simulated LLM weakness: fine on short inputs, sloppy on long ones.
            rv = re.search(r"Remove all vowels from '([a-z]*)'", messages[-1]["content"])
            if rv and messages[-1]["role"] == "user" and not messages[-1]["content"].startswith("OBSERVATION"):
                s = rv.group(1)
                return "FINAL: " + ("".join(c for c in s if c not in "aeiou") if len(s) <= 10 else s)
            return self.solver.generate(instructions, messages)
        first = messages[0]["content"]
        fam = re.search(r"Family: (\w+)", first).group(1)
        attempt = sum(1 for m in messages if m["role"] == "assistant")
        if fam == "digit_sum" and attempt == 0:
            pairs = re.findall(r"task: '(.*?)'\n  answer: '(.*?)'", first)
            table = {t: a for t, a in pairs}
            return ("```python\nTABLE = %r\ndef applies(task):\n    return 'sum of the digits' in task\n"
                    "def solve(task):\n    return TABLE.get(task, '0')\n```" % table)
        if fam == "reverse_binary" and attempt == 0:
            code = _RB_COMPOSE if "Verified library skills are available" in first else _RB_SCRATCH
            return "```python\n" + code + "```"
        cands = self.scripts.get(fam, [])
        if attempt < len(cands):
            return "```python\n" + cands[attempt] + "```"
        return "I don't know how to write a program for this family."
