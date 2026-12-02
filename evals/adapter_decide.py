"""
Merge per-family results from adapter_pair_eval.py and apply the
champion/challenger rule (src/adapters.py): promote only if mean test accuracy
improves by a margin and no family/split drops by more than the tolerance.
Writes decision.json and a Markdown summary (for the GitHub job summary).

    python evals/adapter_decide.py results/*.json --summary summary.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters import AdapterRegistry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default="decision.json")
    ap.add_argument("--tolerance", type=float, default=0.10)
    a = ap.parse_args()
    files = [f for p in a.results for f in glob.glob(p)]
    cand, champ, runs = {}, {}, {}
    for f in files:
        r = json.load(open(f))
        cand.update(r["candidate"]); champ.update(r["champion"])
        runs = {"candidate": r["candidate_run"], "champion": r["champion_run"]}
    mean = lambda d: sum(v for k, v in d.items() if k.endswith("/test")) / max(1, sum(k.endswith("/test") for k in d))
    cand["mean_test"], champ["mean_test"] = mean(cand), mean(champ)
    reg = AdapterRegistry(path=None, tolerance=a.tolerance)
    reg.roles["answerer"] = {"champion": {"name": runs["champion"], "metrics": champ, "wrong": 0}, "history": []}
    ok, why = reg.propose("answerer", {"name": runs["candidate"], "metrics": cand, "wrong": 0}, "mean_test")
    decision = {"promote": ok, "reason": why, "candidate": runs["candidate"], "champion": runs["champion"],
                "candidate_metrics": cand, "champion_metrics": champ}
    json.dump(decision, open(a.out, "w"), indent=2)
    lines = [f"## Adapter decision: {'PROMOTE' if ok else 'REJECT'}", "", f"Reason: {why}", "",
             f"candidate `{runs['candidate']}` vs champion `{runs['champion']}`", "",
             "| family/split | champion | candidate |", "|---|---|---|"]
    for k in sorted(cand):
        lines.append(f"| {k} | {champ.get(k, float('nan')):.0%} | {cand[k]:.0%} |")
    md = "\n".join(lines)
    print(md)
    if a.summary:
        open(a.summary, "a").write(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
