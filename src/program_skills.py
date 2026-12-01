"""
Stage 3b: a library of *program* skills — model-written, verified, persistent.

Unlike the exact-match answer cache in skills.py, a program skill is code with
`applies(task) -> bool` and `solve(task) -> str`, so it generalizes to unseen
tasks of the same family. Skills enter the library only through the Learner's
evaluation gate; each carries its validation metrics and provenance, and the
library is versioned on disk so any update can be audited or rolled back.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

from sandbox import run_skills


@dataclass
class ProgramSkill:
    name: str
    family: str
    code: str
    val_acc: float
    ood_acc: float | None = None
    provenance: dict = field(default_factory=dict)


@dataclass
class ProgramSkillLibrary:
    path: str | None = None
    skills: list[ProgramSkill] = field(default_factory=list)
    version: int = 0
    history: list[dict] = field(default_factory=list)

    # --- persistence ------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "ProgramSkillLibrary":
        if not os.path.exists(path):
            return cls(path=path)
        data = json.load(open(path, encoding="utf-8"))
        return cls(path=path, skills=[ProgramSkill(**s) for s in data["skills"]],
                   version=data["version"], history=data.get("history", []))

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": self.version, "skills": [asdict(s) for s in self.skills],
                       "history": self.history}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)  # atomic

    # --- updates ----------------------------------------------------------
    def with_skill(self, skill: ProgramSkill) -> "ProgramSkillLibrary":
        """Candidate library (not persisted) with `skill` replacing its family's."""
        others = [s for s in self.skills if s.family != skill.family]
        return ProgramSkillLibrary(path=None, skills=others + [skill], version=self.version)

    def commit(self, skill: ProgramSkill, note: str) -> None:
        self.skills = [s for s in self.skills if s.family != skill.family] + [skill]
        self.version += 1
        self.history.append({"version": self.version, "action": "add", "skill": skill.name,
                             "family": skill.family, "note": note})
        self.save()

    def rollback(self, family: str, note: str) -> None:
        self.skills = [s for s in self.skills if s.family != family]
        self.version += 1
        self.history.append({"version": self.version, "action": "remove",
                             "family": family, "note": note})
        self.save()

    # --- inference --------------------------------------------------------
    def solve_batch(self, tasks: list[str]) -> list[tuple[str | None, str | None]]:
        """For each task: (answer, skill_name) from the best applicable skill,
        or (None, None) if no skill fires. Ranked by validation accuracy."""
        if not self.skills or not tasks:
            return [(None, None)] * len(tasks)
        ranked = sorted(self.skills, key=lambda s: s.val_acc, reverse=True)
        res = run_skills([s.code for s in ranked], tasks)
        out = []
        for j in range(len(tasks)):
            pick = (None, None)
            for s, r in zip(ranked, res):
                if r["rows"] and r["rows"][j][0] and r["rows"][j][1] is not None:
                    pick = (r["rows"][j][1], s.name)
                    break
            out.append(pick)
        return out

    def solve(self, task: str) -> tuple[str | None, str | None]:
        return self.solve_batch([task])[0]
