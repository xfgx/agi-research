"""
Stage 4a: open-ended curriculum — the agent proposes its own task families.

The base model writes a new family as a generator `generate(rng, hard) ->
(task, answer)`. Because the gold answers then come from model-written code, a
family is admitted only after independent checks:

  - VALID      static check + sandboxed run; deterministic for a fixed seed;
               answers are short non-empty strings.
  - DIVERSE    >= 80% distinct tasks; the `hard` split differs from the easy one.
  - NOVEL      new name; task template differs from every existing family;
               no existing skill fires on its tasks.
  - GROUNDED   the base model, answering easy instances on its own (no skills,
               lenient grading), agrees with the generator's gold on >= 60%.
               Two independent routes (program vs. direct reasoning) must
               agree before the generator's labels are trusted.

Admitted families are persisted (families.json) and registered for sampling,
then the Learner treats them like built-in ones.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, asdict

from learner import extract_code, lenient
from program_skills import ProgramSkillLibrary
from sandbox import run_generator
from task_families import DYNAMIC, FAMILIES, register_family, sample

FAMILY_WRITER = """You design new practice task families for an AI agent that learns by
writing small programs. Propose ONE new family that:
  - is fully checkable: every task has exactly one correct short answer string;
  - is solvable by a short deterministic Python program;
  - is easy for a person on small instances, but error-prone to do "in your head"
    on large ones (long strings, big numbers, many items);
  - is clearly different from the existing families listed below.
Reply in exactly this format:
NAME: <snake_case_name>
DESCRIPTION: <one line>
```python
def generate(rng, hard):
    # rng is a random.Random instance; use only rng.* for randomness.
    # hard=True must make instances clearly larger/harder.
    # return (task_text, answer_text); the task text must state the exact answer format.
    ...
```
Standard library only (re, math, string, itertools, collections, functools,
fractions, decimal, statistics, operator); no I/O; no names starting with underscore."""

_NAME = re.compile(r"NAME:\s*([a-z][a-z0-9_]{2,30})")
_DESC = re.compile(r"DESCRIPTION:\s*(.+)")


@dataclass
class FamilySpec:
    name: str
    description: str
    code: str
    checks: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


def _template(task: str) -> str:
    """Task text with quoted payloads and numbers masked; first 5 words."""
    t = re.sub(r"\d+", "N", re.sub(r"'[^']*'", "Q", task))
    return " ".join(re.findall(r"[a-z]+", t.lower())[:5])


@dataclass
class Curriculum:
    agent: object                         # agent.Agent (model used for proposing + grounding)
    path: str | None = None               # families.json
    library: object = None                # ProgramSkillLibrary, for the novelty check
    n_check: int = 30
    n_ground: int = 10
    agree_threshold: float = 0.6
    model_name: str = "unknown"
    families: list[FamilySpec] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    # --- persistence ------------------------------------------------------
    def load(self) -> "Curriculum":
        if self.path and os.path.exists(self.path):
            self.families = [FamilySpec(**d) for d in json.load(open(self.path, encoding="utf-8"))]
        for f in self.families:
            register_family(f.name, f.code)
        return self

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump([asdict(f) for f in self.families], fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    # --- proposing --------------------------------------------------------
    def _existing(self) -> list[str]:
        return list(FAMILIES) + [n for n in DYNAMIC]

    def _prompt(self) -> str:
        lines = [f"- {n}: e.g. {sample(n, 1, 0)[0][0]!r}" for n in self._existing()]
        return "Existing families (do NOT duplicate):\n" + "\n".join(lines) + "\nPropose one new family."

    def propose(self, target: int = 3, max_attempts: int = 6) -> list[FamilySpec]:
        messages = [{"role": "user", "content": self._prompt()}]
        accepted: list[FamilySpec] = []
        for attempt in range(1, max_attempts + 1):
            if len(accepted) >= target:
                break
            out = self.agent.model.generate(FAMILY_WRITER, messages)
            messages.append({"role": "assistant", "content": out})
            spec, reason = self._parse(out, attempt)
            if spec is not None:
                reason = self.validate(spec)
            if reason is None:
                self.families.append(spec)
                register_family(spec.name, spec.code)
                self.save()
                accepted.append(spec)
                self.events.append({"event": "family-accept", "name": spec.name, "attempt": attempt,
                                    "checks": spec.checks})
                feedback = (f"Accepted '{spec.name}'. Propose another family, different from all "
                            "existing ones.\n" + self._prompt())
            else:
                self.events.append({"event": "family-reject", "name": spec.name if spec else None,
                                    "attempt": attempt, "reason": reason})
                feedback = f"Rejected: {reason}. Propose a corrected or different family."
            messages.append({"role": "user", "content": feedback})
        return accepted

    def _parse(self, out: str, attempt: int):
        name, desc, code = _NAME.search(out or ""), _DESC.search(out or ""), extract_code(out)
        if not name or not code:
            return None, "reply must contain NAME: and a python code block"
        return FamilySpec(name=name.group(1), description=desc.group(1).strip() if desc else "",
                          code=code, provenance={"model": self.model_name, "attempt": attempt,
                                                 "code_sha256": hashlib.sha256(code.encode()).hexdigest()[:16]}), None

    # --- validation -------------------------------------------------------
    def validate(self, spec: FamilySpec) -> str | None:
        if spec.name in self._existing():
            return f"name '{spec.name}' already exists"
        n = self.n_check
        jobs = [("check:a", False, n), ("check:a", False, n), ("check:b", True, n)]
        res = run_generator(spec.code, jobs)
        if res["jobs"] is None:
            return f"generator failed: {res['error']}"
        easy, again, hard = res["jobs"]
        if easy != again:
            return "generator is not deterministic for a fixed seed"
        if any(not a.strip() or len(a) > 200 for _, a in easy + hard):
            return "answers must be non-empty strings of <= 200 chars"
        uniq = len({t for t, _ in easy}) / n
        if uniq < 0.8:
            return f"tasks not diverse enough ({uniq:.0%} distinct)"
        if sum(len(t) for t, _ in hard) <= sum(len(t) for t, _ in easy):
            return "hard=True does not produce larger instances"
        tmpl = _template(easy[0][0])
        for other in self._existing():
            if _template(sample(other, 1, 0)[0][0]) == tmpl:
                return f"duplicates existing family '{other}' (same task template)"
        if self.library is not None and self.library.skills:
            fires = [a for a, _ in self.library.solve_batch([t for t, _ in easy])]
            hit = sum(a is not None for a in fires) / n
            if hit > 0.2:
                return f"existing skills already cover {hit:.0%} of its tasks (not novel)"
        ground = easy[: self.n_ground]
        ans = self.agent.run_batch([t for t, _ in ground], program_skills=ProgramSkillLibrary())
        agree = lenient(ans, [a for _, a in ground])
        spec.checks = {"distinct": uniq, "agreement_easy": agree, "n_ground": len(ground)}
        if agree < self.agree_threshold:
            return (f"only {agree:.0%} agreement between generator answers and independent "
                    "direct answers on easy instances (labels not trusted)")
        return None
