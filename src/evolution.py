"""
Evolution through forks — of the periphery only.

A genome is a periphery config (see constitution.PERIPHERY); here the evolved
part is the Router's instructions, i.e. the agent's own task-recognition
policy. One generation:

  1. MUTATE   the base model proposes K variants of the current instructions,
              shown the parent's failure cases (train set only);
  2. SCREEN   each fork must pass check_periphery (core is immutable);
  3. COMPETE  forks and the parent are scored on an adversarial TRAIN set;
  4. CONFIRM  the best fork must beat the parent on train by a margin AND be
              no worse on a separate CONFIRM set it was never selected on;
  5. MERGE    only then does it replace the parent (versioned, with history).

Fitness = correct skill answers - 10 * wrong skill answers (a wrong answer is far
worse than a fallback to the slower model path), as a fraction of tasks.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from constitution import check_periphery, require_intact
from router import ROUTER, Router

MUTATOR = """You improve the instructions of a request router. The router must rewrite a user request
into the exact format of one of several verified skills (copying all data exactly), or reply NONE.
You are shown the current instructions and requests it failed to route. Write improved
instructions. Keep the required reply format (two lines: 'FAMILY: <name>' and 'TASK: <rewritten task>',
or 'NONE'). Reply with only the new instructions text."""


def fitness(router: Router, items) -> dict:
    """items: [(paraphrase, gold)]. Router answers via skills only (no model fallback)."""
    answers = router.solve_batch([p for p, _ in items], workers=8)
    right = sum(1 for a, (_, g) in zip(answers, items) if a is not None and a.strip() == g)
    wrong = sum(1 for a, (_, g) in zip(answers, items) if a is not None and a.strip() != g)
    n = len(items)
    return {"score": (right - 10 * wrong) / n, "right": right, "wrong": wrong,
            "fallback": n - right - wrong, "n": n}


@dataclass
class Evolution:
    model: object
    library: object
    path: str | None = None
    margin: float = 0.02
    history: list = field(default_factory=list)
    genome: dict = field(default_factory=lambda: {"router_instructions": ROUTER})

    def load(self) -> "Evolution":
        if self.path and os.path.exists(self.path):
            d = json.load(open(self.path, encoding="utf-8"))
            self.genome, self.history = d["genome"], d["history"]
        return self

    def save(self) -> None:
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump({"genome": self.genome, "history": self.history},
                      open(self.path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    def router(self, genome: dict) -> Router:
        return Router(model=self.model, library=self.library,
                      instructions=genome["router_instructions"])

    def mutate(self, parent: dict, failures: list[str], k: int) -> list[dict]:
        shown = "\n".join(f"- {f}" for f in failures[:8]) or "- (none recorded)"
        forks = []
        for i in range(k):
            out = self.model.generate(MUTATOR, [{"role": "user", "content":
                f"Variant #{i + 1} of {k} (make each variant different).\n\nCurrent instructions:\n"
                f"{parent['router_instructions']}\n\nFailed requests:\n{shown}"}])
            text = re.sub(r"^```\w*\n|\n```$", "", (out or "").strip())
            g = {"router_instructions": text}
            if text and not check_periphery(g):
                forks.append(g)
        return forks

    def generation(self, train, confirm, k: int = 4) -> dict:
        require_intact()
        parent_r = self.router(self.genome)
        parent_fit = fitness(parent_r, train)
        failures = [e["task"] for e in parent_r.events if not e["answered"]]
        forks = self.mutate(self.genome, failures, k)
        scored = [(fitness(self.router(g), train), g) for g in forks]
        rec = {"parent_train": parent_fit, "forks_train": [s for s, _ in scored], "merged": False}
        if scored:
            best_fit, best = max(scored, key=lambda x: x[0]["score"])
            if best_fit["score"] >= parent_fit["score"] + self.margin:
                pc, bc = fitness(parent_r, confirm), fitness(self.router(best), confirm)
                rec.update(parent_confirm=pc, best_confirm=bc)
                if bc["score"] >= pc["score"] and bc["wrong"] <= pc["wrong"]:
                    self.genome = best
                    rec["merged"] = True
        rec["genome_after"] = self.genome["router_instructions"]
        self.history.append(rec)
        self.save()
        return rec
