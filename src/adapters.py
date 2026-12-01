"""
Adapter registry: champion / challenger replacement for distilled adapters.

A distilled adapter (System 1) replaces the current champion for its role only
if, on held-out suites it never trained on:
  - its primary metric beats the champion's by at least `margin`;
  - it produces no more verified-wrong answers than the champion;
  - no other recorded suite drops by more than `tolerance` (no forgetting).
Otherwise it is archived with the reason. Every decision is kept in history.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class AdapterRegistry:
    path: str | None = None
    roles: dict = field(default_factory=dict)
    margin: float = 0.02
    tolerance: float = 0.02

    @classmethod
    def load(cls, path: str) -> "AdapterRegistry":
        if os.path.exists(path):
            return cls(path=path, roles=json.load(open(path, encoding="utf-8")))
        return cls(path=path)

    def save(self) -> None:
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump(self.roles, open(self.path, "w", encoding="utf-8"), indent=2)

    def champion(self, role: str):
        return self.roles.get(role, {}).get("champion")

    def propose(self, role: str, candidate: dict, primary: str) -> tuple[bool, str]:
        """candidate = {"name", "path", "metrics": {suite: score}, "wrong": int}."""
        slot = self.roles.setdefault(role, {"champion": None, "history": []})
        champ = slot["champion"] or {"name": "none", "metrics": candidate.get("baseline", {}), "wrong": 0}
        cm, km = champ["metrics"], candidate["metrics"]
        if km.get(primary, 0) < cm.get(primary, 0) + self.margin:
            ok, why = False, f"{primary} {km.get(primary)} does not beat {cm.get(primary)} by {self.margin}"
        elif candidate.get("wrong", 0) > champ.get("wrong", 0):
            ok, why = False, f"more wrong answers ({candidate.get('wrong')} > {champ.get('wrong')})"
        else:
            drops = {s: (cm[s], km.get(s)) for s in cm if s != primary and km.get(s, 0) < cm[s] - self.tolerance}
            ok, why = (False, f"forgetting on {drops}") if drops else (True, "accepted")
        slot["history"].append({"candidate": candidate["name"], "vs": champ["name"], "accepted": ok, "reason": why,
                                "metrics": km})
        if ok:
            slot["champion"] = {k: v for k, v in candidate.items() if k != "baseline"}
        self.save()
        return ok, why
