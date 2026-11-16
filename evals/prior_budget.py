"""Prior-budget game for skill admission.

This deterministic experiment separates three questions:
1. Can the cache save policy calls?
2. Does operator scoping prevent cross-domain transfer?
3. Does the gate reject unseen residue that may change the program?

The fallback policy is a trusted arithmetic oracle for evaluation only. It is
not a claim about model performance and makes no network calls.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

_NUMBER = re.compile(r"(?<![A-Za-z])-?\d+")


@dataclass(frozen=True)
class TaskInfo:
    operator: str | None
    values: tuple[int, ...]
    residue: tuple[str, ...]
    program: str
    truth: int


@dataclass
class PriorBudgetLibrary:
    lexicon: tuple[str, ...]
    residue_aware: bool
    min_support: int = 2
    evidence: list[TaskInfo] = field(default_factory=list)
    benign_residue: set[str] = field(default_factory=set)
    calls: int = 0
    saved: int = 0
    false_admissions: int = 0
    abstentions: int = 0

    def _parse(self, task: str) -> TaskInfo:
        low = task.lower()
        values = tuple(int(x) for x in _NUMBER.findall(low))
        operator = None
        marker = None
        if "times" in low or "*" in low:
            operator, marker = "*", "times" if "times" in low else "*"
        elif "plus" in low or "add" in low or "+" in low:
            operator, marker = "+", "plus" if "plus" in low else "add" if "add" in low else "+"

        residue_text = low
        if marker:
            residue_text = residue_text.replace(marker, " ")
        for value in values:
            residue_text = residue_text.replace(str(value), " ")
        residue = tuple(token for token in re.findall(r"[a-z]+", residue_text)
                        if token not in {"and", "what", "is"})

        if operator == "*" and "halve" in low:
            truth = values[0] * values[1] // 2
            program = "(p0*p1)/2"
        elif operator == "*" and "squared" in low:
            truth = (values[0] * values[1]) ** 2
            program = "(p0*p1)**2"
        elif operator == "*":
            truth = values[0] * values[1]
            program = "p0*p1"
        elif operator == "+":
            truth = values[0] + values[1]
            program = "p0+p1"
        else:
            truth = 0
            program = "unknown"
        return TaskInfo(operator, values, residue, program, truth)

    def _known_operator(self, operator: str | None) -> bool:
        if operator == "*":
            return "*" in self.lexicon or "times" in self.lexicon or "multiply" in self.lexicon or "multiplied" in self.lexicon
        if operator == "+":
            return "+" in self.lexicon or "plus" in self.lexicon or "add" in self.lexicon
        return False

    def observe(self, task: str) -> None:
        info = self._parse(task)
        if info.operator == "*" and info.program == "p0*p1":
            self.evidence.append(info)
            if len(self.evidence) >= self.min_support:
                # A residue is learned as decorative only after it has been
                # observed on the same executed program.
                for item in self.evidence:
                    if item.program == "p0*p1":
                        self.benign_residue.update(item.residue)

    def propose(self, task: str) -> tuple[int | None, str]:
        info = self._parse(task)
        if len(self.evidence) < self.min_support:
            self.abstentions += 1
            return None, "insufficient support"
        if not self._known_operator(info.operator) or info.operator != "*":
            self.abstentions += 1
            return None, "operator not in learned domain"
        if self.residue_aware and not set(info.residue) <= self.benign_residue:
            self.abstentions += 1
            return None, "unseen residue"
        self.saved += 1
        # This is the intentionally naive/scoped cached program: composition
        # is caught by the residue-aware mode, not by operator-only mode.
        return info.values[0] * info.values[1], "cached multiplication"

    def answer(self, task: str) -> int:
        self.calls += 1
        return self._parse(task).truth


def run(mode: str) -> dict:
    lexicons = {
        "none": (),
        "minimal": ("*", "times"),
        "full": ("*", "times", "multiply", "multiplied", "plus", "add"),
    }
    library = PriorBudgetLibrary(lexicons[mode], residue_aware=mode == "full")
    for task in ("5 times 7", "compute 5 times 7", "9 times 9"):
        library.calls += 1
        library.observe(task)
    tests = (
        ("17 times 23", 391),
        ("compute 4 times 11", 44),
        ("add 17 and 23", 40),
        ("compute 4 times 11 then halve it", 22),
        ("compute 4 times 11 squared", 1936),
    )
    for task, truth in tests:
        if mode == "none":
            library.abstentions += 1
            library.answer(task)
            continue
        prediction, _ = library.propose(task)
        if prediction is None:
            library.answer(task)
        elif prediction != truth:
            library.false_admissions += 1
    prior_chars = sum(len(x) for x in library.lexicon)
    return {
        "mode": mode,
        "prior_chars": prior_chars,
        "test_calls": library.calls - 3,
        "saved": library.saved,
        "false_admissions": library.false_admissions,
        "abstentions": library.abstentions,
        "benign_residue": sorted(library.benign_residue),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["none", "minimal", "full"], default=None)
    args = parser.parse_args()
    rows = [run(args.mode)] if args.mode else [run(mode) for mode in ("none", "minimal", "full")]
    for row in rows:
        print(row)
    return 0 if all(row["false_admissions"] == 0 for row in rows if row["mode"] == "full") else 1


if __name__ == "__main__":
    raise SystemExit(main())
