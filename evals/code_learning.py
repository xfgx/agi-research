"""
Stage 10 evaluation: learning on open-ended coding tasks graded by hidden tests.

Arms, on the same fresh TEST tasks (hidden tests are the only grade):
  direct          one attempt
  repair          up to R rounds; feedback = failing PUBLIC tests only
  memory          one attempt, prompt includes the 2 most similar VERIFIED solutions
                  from the agent's own past (a training stream it solved earlier)
  memory+repair   both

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

    def add(self, task, code):
        self.items.append((task, code))

    def retrieve(self, task, k=2):
        q = tokens(task)
        scored = sorted(self.items, key=lambda it: -len(q & tokens(it[0])))
        return [it for it in scored[:k] if q & tokens(it[0])]


def attempt(model, t, memory=None, rounds=1):
    msgs = []
    prefix = ""
    if memory is not None:
        ex = memory.retrieve(t["task"])
        if ex:
            prefix = "Verified solutions you wrote earlier for similar tasks (they passed all tests):\n" + \
                     "\n\n".join(f"Task:\n{a}\nSolution:\n```python\n{c}\n```" for a, c in ex) + "\n\nNow the new task:\n"
    msgs.append({"role": "user", "content": prefix + t["task"]})
    code = None
    for r in range(rounds):
        out = model.generate(SYSTEM, msgs) or ""
        code = extract_code(out)
        pub = run_tests(code, t["fn"], t["public"])
        if pub["passed"] == pub["total"] or r == rounds - 1:
            break
        fb = pub["error"] or "\n".join(f"- {t['fn']}({', '.join(map(repr, a))}) should be {e!r}, got {g}"
                                       for a, e, g in pub["failures"][:3])
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": f"Your function fails these example tests:\n{fb}\nFix it. Reply with only the code block."}]
    hid = run_tests(code, t["fn"], t["hidden"])
    return {"code": code, "hidden_pass": hid["passed"] == hid["total"], "hidden_frac": hid["passed"] / hid["total"]}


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
    tr = list(pool.map(lambda t: attempt(model, t, rounds=a.rounds), train))
    mem = Memory()
    for t, r in zip(train, tr):
        if r["hidden_pass"]:
            mem.add(t["task"], r["code"])
    print(f"training stream: {sum(r['hidden_pass'] for r in tr)}/{len(train)} verified -> memory size {len(mem.items)}",
          flush=True)

    res = {}
    for arm, kw in (("direct", {}), ("repair", {"rounds": a.rounds}), ("memory", {"memory": mem}),
                    ("memory+repair", {"memory": mem, "rounds": a.rounds})):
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
        json.dump({"results": res, "train_verified": sum(r["hidden_pass"] for r in tr), "n_train": len(train)},
                  open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
