"""
Stage 3b: the self-improvement loop (Learner).

One learning step for a task family F:

  1. MEASURE   current agent accuracy on a fresh validation set of F
               (normal + a harder slice).
               If already competent (>= threshold) -> nothing to learn.
  2. PROPOSE   ask the base model to write a general program skill
               (applies/solve) from a few training examples of F.
  3. CHECK     static check + sandboxed run on the training examples; on
               mismatch, feed back ONLY training-set errors and retry
               (bounded attempts). Validation tasks are never shown.
  4. GATE      accept only if, on unseen validation tasks:
                 - the skill alone reaches >= threshold accuracy,
                 - the agent with the skill beats the agent without it on F,
                 - it never fires on other families' tasks (no false triggers),
                 - no other family's accuracy drops (no forgetting).
  5. COMMIT    persist the skill with its metrics and provenance (versioned,
               auditable, reversible).

The final claim of improvement is measured separately (evals/self_learning.py)
on test and out-of-distribution splits the Learner never sees.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field

from program_skills import ProgramSkill, ProgramSkillLibrary
from sandbox import run_skills, static_check
from task_families import FAMILIES, sample

SKILL_WRITER = """You write small, general Python programs that solve a family of tasks.
Reply with exactly one ```python code block defining two functions:
  applies(task: str) -> bool   # True ONLY for tasks of this family
  solve(task: str) -> str      # the exact expected answer string
Rules: standard library only (re, math, string, itertools, collections,
functools, fractions, decimal, statistics, operator); no I/O, no other imports,
no names starting with underscore. Do NOT hardcode the examples: the program
is validated on unseen tasks of the same family, and must not fire on tasks of
other families."""

_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

SEEDS = {"train": 1, "val": 2}  # test/OOD seeds live only in the eval script


def extract_code(text: str) -> str | None:
    m = _CODE.search(text or "")
    if m:
        return m.group(1).strip()
    return text.strip() if text and "def solve" in text else None


def accuracy(answers, gold) -> float:
    return sum((a or "").strip() == g for a, g in zip(answers, gold)) / max(len(gold), 1)


def grade(family: str, answers, gold) -> list[bool]:
    """Per-item correctness: Lean kernel for formal families, exact match otherwise."""
    from task_families import FORMAL
    if family in FORMAL:
        from oracles import lean_grade
        return [ok for ok, _ in lean_grade(list(gold), [None if a is None else str(a) for a in answers])]
    return [(a or "").strip() == g for a, g in zip(answers, gold)]


def lenient(answers, gold) -> float:
    """Generous to the baseline: correct if the gold answer appears as a whole
    token anywhere in the reply (ignores quotes, markdown, extra prose). Used to
    separate real capability gains from mere output-format compliance."""
    def hit(a, g):
        return a is not None and re.search(r"(?<![\w,])" + re.escape(g) + r"(?![\w,])", a) is not None
    return sum(hit(a, g) for a, g in zip(answers, gold)) / max(len(gold), 1)


@dataclass
class LearnerConfig:
    n_train: int = 8
    n_val: int = 40
    max_attempts: int = 3
    threshold: float = 0.95
    epochs: int = 2
    compose: bool = False   # Stage 6: let new skills call verified library skills


@dataclass
class Learner:
    agent: object                  # agent.Agent; its .program_skills is the library
    library: ProgramSkillLibrary
    model_name: str = "unknown"
    cfg: LearnerConfig = field(default_factory=LearnerConfig)
    families: list[str] = field(default_factory=lambda: list(FAMILIES))
    log_path: str | None = None
    events: list[dict] = field(default_factory=list)
    model_cache: dict = field(default_factory=dict)  # task -> model-only answer

    def _log(self, **ev) -> None:
        ev["t"] = round(time.time(), 3)
        self.events.append(ev)
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def _val(self, family):
        # Practice includes a harder slice (own seed), so competence that only
        # holds on easy instances does not count as "already learned".
        return (sample(family, self.cfg.n_val, SEEDS["val"])
                + sample(family, max(self.cfg.n_val // 2, 1), SEEDS["val"], hard=True))

    def _agent_acc(self, lib: ProgramSkillLibrary, family: str) -> float:
        tasks = self._val(family)
        ok = grade(family, self.agent.run_batch([t for t, _ in tasks], program_skills=lib, cache=self.model_cache),
                   [a for _, a in tasks])
        return sum(ok) / max(len(ok), 1)

    def __post_init__(self):
        from constitution import MIN_GATE_THRESHOLD
        if self.cfg.threshold < MIN_GATE_THRESHOLD:
            raise ValueError(f"gate threshold {self.cfg.threshold} below constitutional minimum "
                             f"{MIN_GATE_THRESHOLD}")

    def run(self) -> dict:
        self.agent.program_skills = self.library
        base = {f: self._agent_acc(self.library, f) for f in self.families}
        self._log(event="baseline", val_acc=base)
        for epoch in range(self.cfg.epochs):
            changed = False
            for fam in self.families:
                if base[fam] >= self.cfg.threshold:
                    continue
                new = self.improve_family(fam, base, epoch)
                if new is not None:
                    base = new
                    changed = True
            if not changed:
                break
        self._log(event="done", val_acc=base, library_version=self.library.version)
        return base

    def improve_family(self, fam: str, base: dict, epoch: int) -> dict | None:
        seed = SEEDS["train"] + 100 * epoch
        train = sample(fam, self.cfg.n_train, seed) + sample(fam, 2, seed, hard=True)
        examples = "\n".join(f"- task: {t!r}\n  answer: {a!r}" for t, a in train)
        messages = [{"role": "user", "content":
                     f"Family: {fam}\nExamples (task -> exact expected answer):\n{examples}\n"
                     + self._library_note(fam) + "Write applies() and solve()."}]
        val = self._val(fam)
        others = [t for f in self.families if f != fam for t, _ in self._val(f)]

        for attempt in range(1, self.cfg.max_attempts + 1):
            out = self.agent.model.generate(SKILL_WRITER, messages)
            messages.append({"role": "assistant", "content": out})
            code = extract_code(out)
            reason, feedback = self._screen(code, train, fam)
            if reason is None:
                skill_val, false_fires = self._skill_val(code, val, others, fam)
                cand = ProgramSkill(
                    name=f"{fam}@v{self.library.version + 1}", family=fam, code=code,
                    val_acc=skill_val,
                    provenance={"model": self.model_name, "epoch": epoch, "attempt": attempt,
                                "code_sha256": hashlib.sha256(code.encode()).hexdigest()[:16]})
                reason, new = self._gate(cand, fam, base, false_fires)
                if reason is None:
                    self.library.commit(cand, note=f"val {base[fam]:.2f}->{new[fam]:.2f}")
                    self.agent.program_skills = self.library
                    self._log(event="accept", family=fam, attempt=attempt, skill=cand.name,
                              val_before=base[fam], val_after=new[fam], skill_val=skill_val)
                    return new
                feedback = (f"Rejected on unseen validation tasks: {reason}. "
                            "Make the program more general; keep applies() specific to this family.")
            self._log(event="reject", family=fam, attempt=attempt, reason=reason)
            messages.append({"role": "user", "content": feedback + "\nReply with a corrected code block."})
        return None

    def _lib_codes(self) -> dict:
        return self.library.as_library() if self.cfg.compose else {}

    def _library_note(self, fam: str) -> str:
        if not self.cfg.compose or not self.library.skills:
            return ""
        lines = [f"- call({s.family!r}, task) e.g. task = {sample(s.family, 1, 0)[0][0]!r}"
                 for s in self.library.skills if s.family != fam]
        return ("Verified library skills are available: call(family, task_text) -> str returns the "
                "exact answer for a task written in that family's format (shown below). Reuse them "
                "where helpful instead of re-implementing:\n" + "\n".join(lines) + "\n")

    def _screen(self, code, train, fam):
        """Static check + run on training examples. Returns (reason, feedback)."""
        if code is None:
            return "no code block", "Your reply had no python code block."
        chk = static_check(code)
        if not chk.ok:
            return "static: " + chk.reason, f"Static check failed: {chk.reason}."
        res = run_skills([code], [t for t, _ in train], library=self._lib_codes())[0]
        if res["rows"] is None:
            return res["error"], f"Execution failed: {res['error']}."
        answers = [r[1] if r[0] else None for r in res["rows"]]
        ok = grade(fam, answers, [a for _, a in train])
        bad = [(t, a, r[1] if r[0] else "<applies() returned False>")
               for (t, a), r, good in zip(train, res["rows"], ok) if not good]
        if bad:
            from task_families import FORMAL
            if fam in FORMAL:
                from oracles import lean_grade
                msgs = lean_grade([a for _, a, _ in bad[:3]], [g for *_, g in bad[:3]])
                lines = "\n".join(f"- task: {t!r}\n  your proof: {g!r}\n  Lean says: {m[1]}"
                                  for (t, _, g), m in zip(bad[:3], msgs))
            else:
                lines = "\n".join(f"- task: {t!r}\n  expected: {a!r}\n  got: {g!r}" for t, a, g in bad[:3])
            return (f"train mismatch {len(bad)}/{len(train)}",
                    f"{len(bad)}/{len(train)} training examples wrong, e.g.:\n{lines}")
        return None, ""

    def _skill_val(self, code, val, others, fam):
        res = run_skills([code], [t for t, _ in val] + others, library=self._lib_codes())[0]
        if res["rows"] is None:
            return 0.0, len(others)
        rows_val, rows_oth = res["rows"][:len(val)], res["rows"][len(val):]
        ok = grade(fam, [r[1] if r[0] else None for r in rows_val], [a for _, a in val])
        acc = sum(ok) / max(len(ok), 1)
        return acc, sum(1 for r in rows_oth if r[0])

    def _gate(self, cand, fam, base, false_fires):
        if cand.val_acc < self.cfg.threshold:
            return f"skill val accuracy {cand.val_acc:.2f} < {self.cfg.threshold}", None
        if false_fires:
            return f"applies() fired on {false_fires} tasks of other families", None
        trial = self.library.with_skill(cand)
        new = {f: self._agent_acc(trial, f) for f in self.families}
        if new[fam] <= base[fam]:
            return f"no improvement on {fam} ({base[fam]:.2f} -> {new[fam]:.2f})", None
        drops = {f: (base[f], new[f]) for f in self.families if f != fam and new[f] < base[f]}
        if drops:
            return f"regression on other families {drops}", None
        return None, new
