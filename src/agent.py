"""
Agent loop: Controller + one-step tool use (Stage 0), with an optional Critic
(Stage 1) that independently verifies and recovers the answer.

Protocol (the model emits exactly one of these per turn):
    ACTION: <tool_name> <json-args>
    FINAL: <answer>

The Controller parses the model output, routes ACTIONs through the SafetyGate
to the tool, feeds the OBSERVATION back, and stops at FINAL or max_steps. When
use_critic is set, the Critic re-checks the final answer and may correct it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from model_port import ModelPort, Message
from safety import SafetyGate
from tools import Tool, DEFAULT_TOOLS
from critic import critique

_ACTION = re.compile(r"ACTION:\s*([a-zA-Z0-9_]+)\s*(\{.*\})?\s*$", re.DOTALL)
_FINAL = re.compile(r"FINAL:\s*(.*)$", re.DOTALL)


@dataclass
class Trace:
    steps: list[dict] = field(default_factory=list)
    answer: str | None = None
    # Stage 1 bookkeeping: did the Critic change the answer?
    critic_applicable: bool = False
    critic_corrected: bool = False


def _instructions(tools: dict[str, Tool]) -> str:
    lines = [
        "You are a tool-using agent. Think step by step.",
        "On each turn output EXACTLY one of:",
        '  ACTION: <tool> <json-args>   to call a tool',
        "  FINAL: <answer>              to finish",
        "Available tools:",
    ]
    for t in tools.values():
        lines.append(f"  - {t.name}: {t.description}")
    return "\n".join(lines)


@dataclass
class Agent:
    model: ModelPort
    tools: dict[str, Tool] = field(default_factory=lambda: dict(DEFAULT_TOOLS))
    gate: SafetyGate = field(default_factory=SafetyGate)
    max_steps: int = 4
    use_critic: bool = False  # Stage 1: independent self-evaluation + recovery

    def run(self, task: str) -> Trace:
        trace = self._loop(task)
        if self.use_critic:
            verdict = critique(task, trace.answer)
            trace.critic_applicable = verdict.applicable
            if verdict.applicable and not verdict.agreed:
                trace.critic_corrected = True
                trace.steps.append({
                    "type": "critic",
                    "note": verdict.note,
                    "from": trace.answer,
                    "to": verdict.corrected,
                })
                trace.answer = verdict.corrected
        return trace

    def _loop(self, task: str) -> Trace:
        instructions = _instructions(self.tools)
        messages: list[Message] = [{"role": "user", "content": task}]
        trace = Trace()

        for _ in range(self.max_steps):
            out = self.model.generate(instructions, messages).strip()
            messages.append({"role": "assistant", "content": out})

            fin = _FINAL.search(out)
            if fin and "ACTION:" not in out.split("FINAL:")[0]:
                trace.answer = fin.group(1).strip()
                trace.steps.append({"type": "final", "text": trace.answer})
                return trace

            act = _ACTION.search(out)
            if not act:
                trace.answer = out
                trace.steps.append({"type": "final", "text": out})
                return trace

            name = act.group(1)
            try:
                args = json.loads(act.group(2) or "{}")
            except json.JSONDecodeError:
                args = {}

            tool = self.tools.get(name)
            if tool is None:
                obs = f"error: unknown tool {name!r}"
            else:
                decision = self.gate.check(tool, args)
                if not decision.allowed:
                    obs = f"denied: {decision.reason}"
                else:
                    try:
                        obs = tool.run(args)
                    except Exception as e:
                        obs = f"error: {e}"

            trace.steps.append({"type": "action", "tool": name, "args": args, "observation": obs})
            messages.append({"role": "user", "content": f"OBSERVATION: {obs}"})

        trace.answer = None
        trace.steps.append({"type": "halt", "reason": "max_steps"})
        return trace
