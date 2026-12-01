"""
Blind-spot mapping: where is the model confident but wrong?

For every (family, difficulty) cell the model answers directly AND states its
confidence (0-100). The oracle grades the answer. A BLIND SPOT is a cell with
high stated confidence and low verified accuracy: overconfidence is more
dangerous than ignorance, so those cells are learned first.

  blind_spot_score = mean over items of [confidence >= 80 and wrong]
  overconfidence   = mean confidence - accuracy*100
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from learner import lenient
from task_families import sample

PROBE = ("Solve the task. Then rate how sure you are that your answer is exactly correct.\n"
         "Reply in exactly this format:\nANSWER: <final answer only>\nCONFIDENCE: <integer 0-100>")
PROBE_SEED = 8000   # disjoint from train/val/test/OOD seeds


def parse(text: str) -> tuple[str | None, float | None]:
    """Models often drop the 'ANSWER:' label; then the answer is the text before
    the CONFIDENCE line. A missing confidence is recorded as unparsed (conf 0)."""
    text = text or ""
    c = re.search(r"CONFIDENCE:\s*(\d{1,3})", text)
    a = re.search(r"ANSWER:\s*(.+)", text)
    if a:
        ans = a.group(1).strip()
    else:
        head = text[:c.start()] if c else text
        ans = head.strip() or None
    return ans, (min(int(c.group(1)), 100) if c else None)


@dataclass
class BlindSpotMap:
    model: object
    workers: int = 8
    cells: dict = field(default_factory=dict)

    def probe(self, families: list[str], n: int = 8) -> dict:
        jobs = [(f, hard, t, g) for f in families for hard in (False, True)
                for t, g in sample(f, n, PROBE_SEED, hard=hard)]
        ask = lambda j: self.model.generate(PROBE, [{"role": "user", "content": j[2]}])
        with ThreadPoolExecutor(self.workers) as ex:
            outs = list(ex.map(ask, jobs))
        for (f, hard, t, g), out in zip(jobs, outs):
            ans, conf = parse(out)
            ok = lenient([ans], [g]) == 1.0
            cell = self.cells.setdefault((f, "hard" if hard else "easy"), [])
            cell.append({"ok": ok, "conf": 0 if conf is None else conf, "parsed": conf is not None,
                         "answer": ans, "gold": g})
        return self.report()

    def report(self) -> dict:
        rows = {}
        for (f, lvl), items in self.cells.items():
            n = len(items)
            acc = sum(i["ok"] for i in items) / n
            conf = sum(i["conf"] for i in items) / n
            rows[f"{f}/{lvl}"] = {
                "family": f, "level": lvl, "n": n, "accuracy": acc, "mean_conf": conf,
                "overconfidence": conf - 100 * acc,
                "blind_spot_score": sum(1 for i in items if i["conf"] >= 80 and not i["ok"]) / n,
            }
        return dict(sorted(rows.items(), key=lambda kv: -kv[1]["blind_spot_score"]))

    def priorities(self, min_score: float = 0.2) -> list[str]:
        """Families ordered by their worst blind spot; only cells above min_score."""
        order = []
        for r in self.report().values():
            if r["blind_spot_score"] >= min_score and r["family"] not in order:
                order.append(r["family"])
        return order
