"""
Thinking-mode orchestrator: recognise the structure of a task and send it to
the cheapest mode that is reliably correct for that structure.

Modes:  skill  (verified program, ~0 cost)  ->  code  (model + code tool)
        ->  direct (model reasons in its head)
Structure signature: the task text with quoted payloads and numbers masked
(first words), so "the same kind of task" is recognised without labels.

Learning: on a training stream with oracle feedback, the orchestrator records
per (signature, mode) accuracy, cost and latency, exploring each mode a few
times. Policy: verified skill if one fires; else the cheapest explored mode
whose accuracy >= target; else the most accurate one. The policy optimises
cost per correct answer, not just accuracy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


def signature(task: str) -> str:
    t = re.sub(r"\d+", "N", re.sub(r"'[^']*'|\"[^\"]*\"", "Q", task))
    return " ".join(re.findall(r"[a-z]+", t.lower())[:6])


@dataclass
class Orchestrator:
    library: object                    # ProgramSkillLibrary
    modes: dict                        # name -> fn(task) -> (answer, cost, secs)
    router: object = None              # optional Router for paraphrased skill tasks
    target: float = 0.95
    explore: int = 2
    stats: dict = field(default_factory=dict)   # (sig, mode) -> [n, ok, cost, secs]
    log: list = field(default_factory=list)

    def choose(self, sig: str) -> str:
        names = list(self.modes)
        under = [m for m in names if self.stats.get((sig, m), [0])[0] < self.explore]
        if under:
            return under[0]
        acc = {m: self.stats[(sig, m)][1] / self.stats[(sig, m)][0] for m in names}
        cost = {m: self.stats[(sig, m)][2] / self.stats[(sig, m)][0] for m in names}
        good = [m for m in names if acc[m] >= self.target]
        return min(good, key=lambda m: cost[m]) if good else max(names, key=lambda m: (acc[m], -cost[m]))

    def run(self, task: str, check=None, learn: bool = True):
        """check(answer) -> bool is the oracle; given only on training streams."""
        ans, skill = self.library.solve(task)
        if ans is None and self.router is not None:
            ans = self.router.solve_batch([task])[0]
            skill = "routed" if ans is not None else None
        if ans is not None:
            self.log.append({"task": task, "mode": "skill", "cost": 0.0, "secs": 0.0})
            return ans, "skill", 0.0, 0.0
        sig = signature(task)
        mode = self.choose(sig) if learn else self.exploit(sig)
        ans, cost, secs = self.modes[mode](task)
        if check is not None and learn:
            s = self.stats.setdefault((sig, mode), [0, 0, 0.0, 0.0])
            s[0] += 1; s[1] += bool(check(ans)); s[2] += cost; s[3] += secs
        self.log.append({"task": task, "sig": sig, "mode": mode, "cost": cost, "secs": secs})
        return ans, mode, cost, secs

    def exploit(self, sig: str) -> str:
        names = [m for m in self.modes if self.stats.get((sig, m), [0])[0] > 0]
        if not names:   # unseen structure: use the mode that is best on average
            agg = {}
            for (s, m), v in self.stats.items():
                a = agg.setdefault(m, [0, 0, 0.0])
                a[0] += v[0]; a[1] += v[1]; a[2] += v[2]
            if not agg:
                return list(self.modes)[0]
            return max(agg, key=lambda m: (agg[m][1] / agg[m][0], -agg[m][2] / agg[m][0]))
        acc = {m: self.stats[(sig, m)][1] / self.stats[(sig, m)][0] for m in names}
        cost = {m: self.stats[(sig, m)][2] / self.stats[(sig, m)][0] for m in names}
        good = [m for m in names if acc[m] >= self.target]
        return min(good, key=lambda m: cost[m]) if good else max(names, key=lambda m: (acc[m], -cost[m]))
