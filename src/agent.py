"""
Agent loop: Controller + one-step tool use (Stage 0), an optional Critic
(Stage 1) that independently verifies/recovers the answer, an optional
Skill library (Stage 3) that reuses previously-verified answers, and an
optional ProgramSkillLibrary (Stage 3b) of learned, sandboxed programs.

Protocol (the model emits exactly one of these per turn):
    ACTION: <tool_name> <json-args>
    FINAL: <answer>
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from model_port import ModelPort, Message
from safety import SafetyGate
from tools import Tool, DEFAULT_TOOLS
from critic import critique
from skills import SkillLibrary
from program_skills import ProgramSkillLibrary

_ACTION = re.compile(r"ACTION:\s*([a-zA-Z0-9_]+)\s*(\{.*\})?\s*$", re.DOTALL)
_FINAL = re.compile(r"FINAL:\s*(.*)$", re.DOTALL)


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
    workers: int = 1  # parallel model calls in run_batch (I/O-bound live models)
    use_critic: bool = False  # Stage 1: independent self-evaluation + recovery
    skills: Optional[SkillLibrary] = None  # Stage 3: reuse verified solutions
    program_skills: Optional[ProgramSkillLibrary] = None  # Stage 3b: learned programs
    router: Optional[object] = None  # Stage 5: route paraphrased tasks to skills

    def run(self, task: str) -> Trace:
        # Stage 3: reuse a cached, previously-verified answer if we have one.
        if self.skills is not None:
            cached = self.skills.lookup(task)
            if cached is not None:
                trace = Trace(answer=cached, from_skill=True)
                trace.steps.append({"type": "skill-hit", "answer": cached})
                return trace

        trace = None
        if self.program_skills is not None:
            ans, name = self.program_skills.solve(task)
            if ans is not None:
                trace = Trace(answer=ans, from_skill=True)
                trace.steps.append({"type": "program-skill", "skill": name, "answer": ans})
        if trace is None and self.router is not None:
            ans = self.router.solve_batch([task])[0]
            if ans is not None:
                trace = Trace(answer=ans, from_skill=True)
                trace.steps.append({"type": "routed-skill", "event": self.router.events[-1]})
        if trace is None:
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
                self.skills.learn(task, trace.answer)
        return trace

    def run_batch(self, tasks: list[str], program_skills: Optional[ProgramSkillLibrary] = None,
                  cache: Optional[dict] = None) -> list:
        """Answers for many tasks: learned program skills first (one sandboxed
        batch), the model loop for the rest. `cache` memoizes model-loop
        answers per task so repeated gate evaluations don't re-pay model calls."""
        lib = program_skills if program_skills is not None else self.program_skills
        picks = lib.solve_batch(tasks) if lib is not None else [(None, None)] * len(tasks)
        if self.router is not None:
            miss = [i for i, (a, _) in enumerate(picks) if a is None]
            for i, a in zip(miss, self.router.solve_batch([tasks[i] for i in miss], self.workers)):
                if a is not None:
                    picks[i] = (a, "routed")
        todo = [t for t, (ans, _) in zip(tasks, picks)
                if ans is None and not (cache is not None and t in cache)]
        todo = list(dict.fromkeys(todo))
        if self.workers > 1 and len(todo) > 1:
            with ThreadPoolExecutor(self.workers) as ex:
                fresh = dict(zip(todo, ex.map(lambda t: self._loop(t).answer, todo)))
        else:
            fresh = {t: self._loop(t).answer for t in todo}
        if cache is not None:
            cache.update(fresh)
        lookup = {**(cache or {}), **fresh}
        return [ans if ans is not None else lookup[t] for t, (ans, _) in zip(tasks, picks)]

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
