"""
Agent loop: Controller + one-step tool use (Stage 0), an optional Critic
(Stage 1) that independently verifies/recovers the answer, and an optional
Skill library (Stage 3) that reuses previously-verified answers.

Protocol (the model emits exactly one of these per turn):
    ACTION: <tool_name> <json-args>
    FINAL: <answer>
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from model_port import ModelPort, Message
from safety import SafetyGate
from tools import Tool, DEFAULT_TOOLS
from critic import critique
from skills import SkillLibrary

_ACTION = re.compile(r"ACTION:\s*([a-zA-Z0-9_]+)\s*(\{.*\})?\s*$", re.DOTALL)
_FINAL = re.compile(r"FINAL:\s*(.*)$", re.DOTALL)


def _verified_calculator_expression(trace: "Trace") -> str | None:
    """Return a calculator expression only when its tool result verifies the answer.

    A Critic may be inapplicable to a paraphrased task even though the
    calculator tool produced a trustworthy observation. Conversely, a model
    can emit a wrong FINAL after a correct tool call. Learning must therefore
    compare the final answer with the calculator observation instead of using
    Critic applicability as a proxy.
    """
    if trace.answer is None:
        return None
    answer = trace.answer.strip()
    for step in trace.steps:
        if step.get("type") != "action" or step.get("tool") != "calculator":
            continue
        expression = step.get("args", {}).get("expression")
        observation = step.get("observation")
        if (
            isinstance(expression, str)
            and isinstance(observation, str)
            and observation.strip() == answer
        ):
            return expression
    return None


@dataclass
class Trace:
    steps: list[dict] = field(default_factory=list)
    answer: str | None = None
    # Stage 1 bookkeeping: did the Critic change the answer?
    critic_applicable: bool = False
    critic_corrected: bool = False
    # Stage 3 bookkeeping: did this run reuse a cached skill?
    from_skill: bool = False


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
    skills: Optional[SkillLibrary] = None  # Stage 3: reuse verified solutions
    use_structured_skills: bool = False  # Stage 4: opt-in structural admission

    def run(self, task: str) -> Trace:
        # Stage 3: reuse a cached, previously-verified answer if we have one.
        if self.skills is not None:
            cached = (self.skills.lookup_structured(task)
                      if self.use_structured_skills else self.skills.lookup(task))
            if cached is not None:
                trace = Trace(answer=cached, from_skill=True)
                trace.steps.append({"type": "skill-hit", "answer": cached})
                return trace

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

        # Stage 3: learn only answers we trust. With the Critic on, that means
        # verified/corrected; otherwise only cache when nothing flagged.
        if self.skills is not None and trace.answer is not None:
            verified = (not self.use_critic) or trace.critic_applicable
            if verified:
                if self.use_structured_skills:
                    expression = _verified_calculator_expression(trace)
                    if expression is not None:
                        self.skills.learn_structured(task, expression, trace.answer)
                else:
                    self.skills.learn(task, trace.answer)
            elif self.use_structured_skills:
                # A paraphrased task may not be covered by the independent
                # Critic. The calculator observation is still a sufficient
                # local proof, provided the final answer matches it exactly.
                expression = _verified_calculator_expression(trace)
                if expression is not None:
                    self.skills.learn_structured(task, expression, trace.answer)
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
