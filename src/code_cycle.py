"""
Nightly coding cycle: push the frontier of what the agent can program, and keep
the experience.

  1. FRONTIER   propose new coding task families; admit only corroborated blind spots
  2. PRACTICE   for every admitted family, solve a fresh practice stream (a new seed
                each night) with repair; store hidden-verified solutions in a
                PERSISTENT memory; distil lessons from oracle-corrected mistakes
  3. GATE       keep per family only the lesson that beats "no lesson" on validation
  4. MEASURE    fresh test tasks: direct vs memory (+ gated lessons); per family
  5. EXPORT     verified (task -> solution) traces for a future "coder" adapter

State in state/code/: families.json, memory.json, reports/<day>.json, traces.jsonl.

    python src/code_cycle.py --state state/code --target 2 --attempts 6 --n-practice 4 --n-test 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evals"))

from code_curriculum import CodeCurriculum          # noqa: E402
from code_learning import Memory, attempt, gate_lessons  # noqa: E402
from constitution import require_intact             # noqa: E402


def load_memory(path):
    m = Memory()
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        m.items = [tuple(x) for x in d["items"]]
        m.lessons = [tuple(x) for x in d["lessons"]]
        m.families = d.get("families", {})
    else:
        m.families = {}
    return m


def save_memory(m, path, gated):
    json.dump({"items": m.items, "lessons": m.lessons, "families": m.families, "gated_lessons": gated},
              open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def cycle(model, state, target=2, attempts=6, n_practice=4, n_val=4, n_test=6, rounds=3, workers=12,
          day=None, cap=20):
    require_intact()
    os.makedirs(os.path.join(state, "reports"), exist_ok=True)
    day = day if day is not None else int(time.time() // 86400)
    rep = {"day": day}
    cur = CodeCurriculum(model=model, path=os.path.join(state, "families.json"), workers=workers).load()
    before = len(cur.families)
    if attempts:
        cur.propose(target=target, max_attempts=attempts)
    rep["frontier"] = {"proposals": cur.events, "families_before": before, "families_after": len(cur.families)}
    if not cur.families:
        json.dump(rep, open(os.path.join(state, "reports", f"{day}.json"), "w"), indent=2)
        return rep

    mem = load_memory(os.path.join(state, "memory.json"))
    pool = ThreadPoolExecutor(workers)
    seed0 = 10_000 + 1000 * (day % 1000)            # fresh practice / val / test every night
    practice = [f.make_task(seed0 + i) for f in cur.families for i in range(n_practice)]
    pr = list(pool.map(lambda t: attempt(model, t, memory=mem, rounds=rounds, learn_lessons=mem), practice))
    added = 0
    with open(os.path.join(state, "traces.jsonl"), "a", encoding="utf-8") as tf:
        for t, r in zip(practice, pr):
            if r["hidden_pass"]:
                mem.add(t["task"], r["code"])
                mem.families[t["task"]] = t["template"]
                tf.write(json.dumps({"instruction": t["task"], "response": "```python\n" + r["code"] + "\\n```",
                                     "family": t["template"], "day": day}, ensure_ascii=False) + "\n")
                added += 1
    # cap stored solutions per family (keep the newest)
    by_fam = {}
    for task, code in mem.items:
        by_fam.setdefault(mem.families.get(task), []).append((task, code))
    mem.items = [it for v in by_fam.values() for it in v[-cap:]]
    rep["practice"] = {"tasks": len(practice), "verified": added, "memory_size": len(mem.items),
                       "lessons_total": len(mem.lessons)}

    val = {f.name: [f.make_task(seed0 + 500 + i) for i in range(n_val)] for f in cur.families}
    gated, gate_report = gate_lessons(model, mem, val, workers=workers)
    rep["lesson_gate"] = {k: {**v, "kept": (v["kept"] or "")[:200]} for k, v in gate_report.items()}

    test = [f.make_task(seed0 + 800 + i) for f in cur.families for i in range(n_test)]
    with_mem = Memory.__new__(Memory)
    with_mem.items, with_mem.lessons = mem.items, gated.lessons
    res = {}
    for arm, kw in (("direct", {}), ("memory+gated_lessons", {"memory": with_mem, "lessons": True})):
        rows = list(pool.map(lambda t: attempt(model, t, **kw), test))
        per = {}
        for t, r in zip(test, rows):
            d = per.setdefault(t["template"], [0, 0]); d[0] += r["hidden_pass"]; d[1] += 1
        res[arm] = {"pass": sum(r["hidden_pass"] for r in rows) / len(rows), "per_family": per}
    rep["test"] = res
    save_memory(mem, os.path.join(state, "memory.json"), [(f, l) for _, l, f in gated.lessons])
    json.dump(rep, open(os.path.join(state, "reports", f"{day}.json"), "w"), indent=2, ensure_ascii=False)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state/code")
    ap.add_argument("--target", type=int, default=2)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--n-practice", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from model_port import AdaptionModel
    rep = cycle(AdaptionModel(), a.state, a.target, a.attempts, a.n_practice, a.n_val, a.n_test, workers=a.workers)
    print(json.dumps({k: v for k, v in rep.items() if k != "frontier"}, indent=1, ensure_ascii=False)[:4000])
    print("frontier:", [(e["event"], e.get("fn"), e.get("reason")) for e in rep["frontier"]["proposals"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
