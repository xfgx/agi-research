"""
Stage 4b: compare learning mechanisms on the hardest self-invented families.

Arms (same tasks, same prompt, default output budget):
  base       deepseek-v4-flash, no tools, no memory
  code       deepseek-v4-flash + hosted code_execution tool (per-call code)
  native_si  a dedicated Adaption stack with agentic_memory + self_improvement ON:
             evaluated on T_pre, then PRACTICE on separate tasks with gold-answer
             feedback, then evaluated on T_post (memory has time to build)
  skills     our learned program skills (docs/results/cur2/skills.json), 0 model calls

T_pre = OOD seed 2000, T_post = OOD seed 3000, practice = seed 5000 (disjoint).
Lenient grading. Reports accuracy, empty replies, cost (credits) and latency.

    python evals/compare_mechanisms.py --stack stack/agi-research-si-eval --n 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from learner import lenient                       # noqa: E402
from program_skills import ProgramSkill, ProgramSkillLibrary  # noqa: E402
from task_families import register_family, sample  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2")
INSTR = "Solve the task. Reply with only the final answer, nothing else."


def ask(client, model, messages, tools=None, retries=4):
    """One call with backoff on API errors (rate limits under concurrency).
    A call that still fails is scored as wrong and reported as an error."""
    kw = {"tools": tools} if tools is not None else {}
    err = None
    for i in range(retries + 1):
        t0 = time.time()
        try:
            r = client.responses.create(model=model, instructions=INSTR, input=messages, **kw)
            u = getattr(r, "usage", None)
            return {"text": r.output_text or "", "status": getattr(r, "status", None),
                    "cost": float(getattr(u, "cost", 0) or 0) if u else 0.0,
                    "out_tokens": getattr(u, "output_tokens", 0) if u else 0,
                    "secs": round(time.time() - t0, 1), "retries": i}
        except Exception as e:
            err = f"error:{type(e).__name__}:{str(e)[:120]}"
            time.sleep(5 * 2 ** i)
    return {"text": "", "status": err, "cost": 0.0, "out_tokens": 0, "secs": 0.0, "retries": retries}


def run_arm(client, model, tasks, workers, tools=None):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda t: ask(client, model, [{"role": "user", "content": t}], tools), tasks))


def practice(client, model, items, workers):
    """Attempt each task, then give the gold answer as feedback in the same conversation."""
    def one(item):
        t, gold = item
        first = ask(client, model, [{"role": "user", "content": t}])
        fb = (f"The correct answer is {gold}. " +
              ("You were right. " if lenient([first["text"]], [gold]) else "Your answer was wrong. ") +
              "State briefly a reliable method to get such tasks right next time.")
        second = ask(client, model, [{"role": "user", "content": t},
                                     {"role": "assistant", "content": first["text"] or "(no answer)"},
                                     {"role": "user", "content": fb}])
        return {"first": first, "feedback": second}
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def summarize(rows, gold):
    n = len(gold)
    return {"lenient": lenient([r["text"] for r in rows], gold),
            "empty": sum(1 for r in rows if not r["text"].strip()),
            "errors": sum(1 for r in rows if str(r["status"]).startswith("error")),
            "cost_per_task": sum(r["cost"] for r in rows) / n,
            "secs_per_task": sum(r["secs"] for r in rows) / n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--families", default="longest_common_subsequence,count_inversions,count_palindromic_substrings")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--memory-wait", type=int, default=180)
    ap.add_argument("--out", default="state/compare/compare.json")
    args = ap.parse_args()

    for f in json.load(open(os.path.join(RES, "families.json"), encoding="utf-8")):
        register_family(f["name"], f["code"])
    lib = ProgramSkillLibrary(skills=[ProgramSkill(**s) for s in
                                      json.load(open(os.path.join(RES, "skills.json"), encoding="utf-8"))["skills"]])
    fams = args.families.split(",")
    split = {name: [x for f in fams for x in sample(f, args.n, seed, hard=True)]
             for name, seed in (("pre", 2000), ("post", 3000), ("practice", 5000))}
    fam_of = {name: [f for f in fams for _ in range(args.n)] for name in split}

    import adaption
    client = adaption.Adaption(timeout=900, max_retries=0)
    raw, table = {}, {}

    def record(arm, sp, rows):
        tasks = split[sp]
        raw[f"{arm}/{sp}"] = [{"task": t, "gold": g, **r} for (t, g), r in zip(tasks, rows)]
        table[f"{arm}/{sp}"] = {"all": summarize(rows, [g for _, g in tasks])}
        for f in fams:
            idx = [i for i, x in enumerate(fam_of[sp]) if x == f]
            table[f"{arm}/{sp}"][f] = summarize([rows[i] for i in idx], [tasks[i][1] for i in idx])
        a = table[f"{arm}/{sp}"]["all"]
        print(f"{arm:<10}{sp:<6} lenient {a['lenient']:.0%}  empty {a['empty']}  errors {a['errors']}  "
              f"cost/task {a['cost_per_task']:.5f}  secs/task {a['secs_per_task']:.1f}", flush=True)

    # skills: local, no model calls
    for sp in ("pre", "post"):
        t0 = time.time()
        ans = [a for a, _ in lib.solve_batch([t for t, _ in split[sp]])]
        dt = (time.time() - t0) / len(ans)
        record("skills", sp, [{"text": a or "", "status": "local", "cost": 0.0, "out_tokens": 0, "secs": dt}
                              for a in ans])

    jobs = {
        ("base", "pre"): (args.model, None), ("base", "post"): (args.model, None),
        ("code", "post"): (args.model, [{"type": "code_execution"}]),
        ("native_si", "pre"): (args.stack, None),
    }
    for k, (m, tl) in jobs.items():   # sequential arms: avoid rate limits
        record(k[0], k[1], run_arm(client, m, [t for t, _ in split[k[1]]], args.workers, tl))

    print("practice on the native self-improvement stack ...", flush=True)
    prac = practice(client, args.stack, split["practice"], args.workers)
    raw["native_si/practice"] = prac
    pr = [p["first"] for p in prac]
    print(f"practice first-attempt lenient {lenient([r['text'] for r in pr], [g for _, g in split['practice']]):.0%}",
          flush=True)
    time.sleep(args.memory_wait)
    record("native_si", "post", run_arm(client, args.stack, [t for t, _ in split["post"]], args.workers))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"table": table, "raw": raw}, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\nper family (lenient):")
    for k, v in table.items():
        print(f"  {k:<16}" + "  ".join(f"{f[:14]}={v[f]['lenient']:.0%}" for f in fams))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
