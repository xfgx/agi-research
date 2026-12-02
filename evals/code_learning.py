"""
Stage 10 evaluation: learning on open-ended coding tasks graded by hidden tests.

Arms, on the same fresh TEST tasks (hidden tests are the only grade):
  direct          one attempt
  repair          up to R rounds; feedback = failing PUBLIC tests only
  memory          one attempt, prompt includes the 2 most similar VERIFIED solutions
                  from the agent's own past (a training stream it solved earlier)
  lessons         one attempt, prompt includes short LESSONS the agent distilled from its
                  own oracle-corrected mistakes (first try failed, repaired version passed)
  memory+lessons  both kinds of experience, one attempt
  memory+repair   memory and repair

The memory is built only from training-stream solutions that passed ALL hidden
tests of their own task, so nothing unverified is ever reused.

    python evals/code_learning.py                         # offline mechanics (stub model)
    python evals/code_learning.py --model adaption --n-train 40 --n-test 40 --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from codetasks import run_tests, sample_code_tasks, sample_hard_code_tasks   # noqa: E402
from learner import extract_code                     # noqa: E402

SYSTEM = "You are an expert Python programmer. Follow the requested output format exactly."


def tokens(s):
    return set(re.findall(r"[a-z_]{3,}", s.lower()))


class Memory:
    def __init__(self):
        self.items = []          # (spec text, code)
        self.lessons = []        # (spec text, lesson, family) -- distilled from oracle-corrected mistakes

    def add(self, task, code, family=None):
        self.items.append((task, code))
        if family is not None:
            if not hasattr(self, "fam_of"):
                self.fam_of = {}
            self.fam_of[task] = family

    def add_lesson(self, task, lesson, family=None):
        self.lessons.append((task, lesson, family))

    def retrieve(self, task, k=2, exclude_family=None):
        """exclude_family: hide every stored solution of that family (transfer test)."""
        items = self.items
        if exclude_family is not None:
            fam_of = getattr(self, "fam_of", {})
            items = [it for it in items if fam_of.get(it[0]) != exclude_family]
        q = tokens(task)
        scored = sorted(items, key=lambda it: -len(q & tokens(it[0])))
        return [it for it in scored[:k] if q & tokens(it[0])]

    def retrieve_lessons(self, task, k=3, family=None, exclude_family=None):
        """Lessons are tagged with the task family they were learned on; when the family
        is known, only that family's lessons are used (no cross-family leakage).
        exclude_family: only lessons learned on OTHER families (transfer test)."""
        if exclude_family is not None:
            return [l for _, l, f in self.lessons if f != exclude_family][:k]
        if family is not None:
            return [l for _, l, f in self.lessons if f == family][:k]
        q = tokens(task)
        scored = sorted(self.lessons, key=lambda it: -len(q & tokens(it[0])))
        return [l for t, l, _ in scored[:k] if len(q & tokens(t)) >= 0.5 * len(q)]


LESSON = ("Your first solution failed and a later one passed all hidden tests. In at most two sentences, "
          "state the specific rule you initially got wrong, as advice for future tasks of this kind. "
          "Reply with only the advice.")


def attempt(model, t, memory=None, rounds=1, lessons=False, learn_lessons=None, transfer=False):
    msgs = []
    prefix = ""
    if lessons and memory is not None:
        ls = (memory.retrieve_lessons(t["task"], exclude_family=t.get("template")) if transfer
              else memory.retrieve_lessons(t["task"], family=t.get("template")))
        if ls:
            prefix += "Lessons from your own earlier mistakes on similar tasks (confirmed by tests):\n" + \
                      "\n".join(f"- {l}" for l in ls) + "\n\n"
    if memory is not None:
        ex = memory.retrieve(t["task"], exclude_family=t.get("template") if transfer else None)
        if ex:
            prefix = "Verified solutions you wrote earlier for similar tasks (they passed all tests):\n" + \
                     "\n\n".join(f"Task:\n{a}\nSolution:\n```python\n{c}\n```" for a, c in ex) + "\n\nNow the new task:\n"
    msgs.append({"role": "user", "content": prefix + t["task"]})
    code = None
    first_failed = False
    for r in range(rounds):
        out = model.generate(SYSTEM, msgs) or ""
        code = extract_code(out)
        pub = run_tests(code, t["fn"], t["public"])
        if r == 0 and pub["passed"] < pub["total"]:
            first_failed = True
        if pub["passed"] == pub["total"] or r == rounds - 1:
            msgs.append({"role": "assistant", "content": out})
            break
        fb = pub["error"] or "\n".join(f"- {t['fn']}({', '.join(map(repr, a))}) should be {e!r}, got {g}"
                                       for a, e, g in pub["failures"][:3])
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": f"Your function fails these example tests:\n{fb}\nFix it. Reply with only the code block."}]
    hid = run_tests(code, t["fn"], t["hidden"])
    ok = hid["passed"] == hid["total"]
    if learn_lessons is not None and ok and first_failed:
        lesson = (model.generate(SYSTEM, msgs + [{"role": "user", "content": LESSON}]) or "").strip()
        if lesson:
            learn_lessons.add_lesson(t["task"], lesson[:400], t.get("template"))
    return {"code": code, "hidden_pass": ok, "hidden_frac": hid["passed"] / hid["total"]}


def gate_lessons(model, memory, val_tasks_by_family, workers=8):
    """Keep, per family, the single lesson that most raises the hidden-test pass rate on
    held-out VALIDATION tasks, and only if it beats using no lesson. Lessons are model
    text; this makes them earn their place against the oracle, like skills do."""
    from concurrent.futures import ThreadPoolExecutor
    kept = Memory.__new__(Memory)
    kept.items, kept.lessons = [], []
    report = {}
    pool = ThreadPoolExecutor(workers)
    for fam, vtasks in val_tasks_by_family.items():
        cands = [(t, l) for t, l, f in memory.lessons if f == fam]
        def score(lesson):
            mm = Memory.__new__(Memory)
            mm.items, mm.lessons = [], ([] if lesson is None else [(vtasks[0]["task"], lesson, fam)])
            rows = list(pool.map(lambda t: attempt(model, t, memory=mm, lessons=lesson is not None), vtasks))
            return sum(r["hidden_pass"] for r in rows)
        base = score(None)
        scored = [(score(l), l) for _, l in cands]
        best = max(scored, default=(None, None), key=lambda x: x[0])
        report[fam] = {"baseline": base, "candidates": [s_ for s_, _ in scored], "n": len(vtasks),
                       "kept": best[1] if best[0] is not None and best[0] > base else None}
        if report[fam]["kept"]:
            kept.lessons.append((vtasks[0]["task"], best[1], fam))
    return kept, report


class StubModel:
    """Offline mechanics only: wrong on the first try, then uses the failing example."""
    def generate(self, instructions, messages):
        last = messages[-1]["content"]
        fn = re.search(r"def (\w+)\(", messages[0]["content"].split("Now the new task:")[-1]).group(1)
        if "fails these example tests" in last or "Verified solutions" in messages[0]["content"]:
            return "```python\ndef %s(*a):\n    return 0\n```" % fn
        return "```python\ndef %s(*a):\n    return None\n```" % fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--hard", action="store_true", help="use the hard (unusual-rule) templates")
    a = ap.parse_args()
    if a.model == "mock":
        model = StubModel()
    else:
        from model_port import AdaptionModel
        model = AdaptionModel()
    gen = sample_hard_code_tasks if a.hard else sample_code_tasks
    train = gen(a.n_train, 100, hard=True)
    test = gen(a.n_test, 200, hard=True)
    pool = ThreadPoolExecutor(a.workers)

    # 1. experience: solve the training stream with repair; keep only hidden-verified solutions
    mem = Memory()
    tr = list(pool.map(lambda t: attempt(model, t, rounds=a.rounds, learn_lessons=mem), train))
    for t, r in zip(train, tr):
        if r["hidden_pass"]:
            mem.add(t["task"], r["code"])
    print(f"training stream: {sum(r['hidden_pass'] for r in tr)}/{len(train)} verified -> memory size {len(mem.items)}, "
          f"lessons {len(mem.lessons)}", flush=True)
    for t, l, _ in mem.lessons[:6]:
        print("  lesson:", l.replace("\n", " ")[:200], flush=True)

    res = {}
    for arm, kw in (("direct", {}), ("repair", {"rounds": a.rounds}), ("memory", {"memory": mem}),
                    ("lessons", {"memory": Memory.__new__(Memory), "lessons": True}),
                    ("memory+lessons", {"memory": mem, "lessons": True}),
                    ("memory+repair", {"memory": mem, "rounds": a.rounds})):
        if arm == "lessons":       # lessons only, no solutions
            kw["memory"].items, kw["memory"].lessons = [], mem.lessons
        rows = list(pool.map(lambda t: attempt(model, t, **kw), test))
        res[arm] = {"pass": sum(r["hidden_pass"] for r in rows) / len(rows),
                    "mean_hidden_frac": sum(r["hidden_frac"] for r in rows) / len(rows),
                    "per_template": {}}
        for t, r in zip(test, rows):
            d = res[arm]["per_template"].setdefault(t["template"], [0, 0])
            d[0] += r["hidden_pass"]; d[1] += 1
        print(f"{arm:<14} hidden-test pass {res[arm]['pass']:.0%}  (mean fraction of hidden tests {res[arm]['mean_hidden_frac']:.0%})",
              flush=True)
    if a.out:
        json.dump({"results": res, "train_verified": sum(r["hidden_pass"] for r in tr), "n_train": len(train),
                   "lessons": mem.lessons},
                  open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
