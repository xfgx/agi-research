"""
Plan B: change the WEIGHTS, not the harness. Do weights trained on verified solutions transfer to NEW families?

What the platform offers (adaption SDK 0.20, checked in code): AutoScientist runs supervised fine-tuning
("instruction") and DPO ("alignment", on preference pairs; supervised first, then preference), LoRA or full, with
warm_start from our own checkpoint. There is no online RL, so we use its offline equivalents:
  - rejection-sampling SFT: train only on solutions that PASS oracle tests
  - DPO: pairs (passing solution, failing solution) for the same prompt, a verified preference
Trained checkpoints are downloaded and evaluated locally (no hosted serving).

Split (the point of the experiment): families are divided into TRAIN and HELD-OUT. Nothing from held-out families
(specs, tasks, solutions) enters training. The claim to test is transfer to held-out families, with a paired
bootstrap CI over held-out tasks (student base vs student + adapter), plus no regression on the old families.

    python evals/weight_learning.py build --families F.json --train-frac 0.5 --k 4 --out state/wl   # API: teacher samples
Training launch (next step, not implemented here yet): SFT via evals/distill.py launch on sft.jsonl; DPO needs a
preference-pairs dataset (chosen/rejected columns) and training_method="alignment".
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from self_verify import SYSTEM                   # noqa: E402

TRAIN_SEED, HELDOUT_SEED = 20000, 30000


def split_families(names, train_frac, seed=0):
    """Deterministic family-level split; held-out families never contribute training data."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    k = max(1, min(len(names) - 1, round(len(names) * train_frac)))
    return sorted(names[:k]), sorted(names[k:])


def rows_for_task(t, samples):
    """samples: list of (raw_reply, code). Grade each on the task's oracle tests (public + hidden of a TRAIN task).
    Returns (sft_rows, dpo_rows): SFT = passing replies; DPO = (passing, failing) pairs for the same prompt."""
    tests = t["public"] + t["hidden"]
    graded = []
    for raw, code in samples:
        r = run_tests(code, t["fn"], tests)
        graded.append((raw, r["passed"] == r["total"]))
    good = [raw for raw, ok in graded if ok]
    bad = [raw for raw, ok in graded if not ok]
    sft = [{"prompt": t["task"], "completion": g, "family": t["template"]} for g in good[:1]]
    dpo = [{"prompt": t["task"], "chosen": g, "rejected": b, "family": t["template"]} for g, b in zip(good, bad)]
    return sft, dpo


def build(sample_fn, families, train_frac, k, n_tasks, out_dir, workers=12, heldout=None):
    """sample_fn(task) -> raw reply text. heldout: explicit list of held-out family names (pre-registered);
    otherwise a deterministic random split with train_frac."""
    names = [f.name for f in families]
    if heldout == []:                    # collect for every family; the split is applied when training data is assembled
        held, train = [], sorted(names)
    elif heldout:
        assert set(heldout) <= set(names), "unknown held-out family"
        held, train = sorted(heldout), sorted(n for n in names if n not in heldout)
    else:
        train, held = split_families(names, train_frac)
    tasks = [f.make_task(TRAIN_SEED + i) for f in families if f.name in train for i in range(n_tasks)]
    def sample(t):
        out = []
        for _ in range(k):
            raw = sample_fn(t) or ""
            out.append((raw, extract_code(raw)))
        return rows_for_task(t, out)
    res = list(ThreadPoolExecutor(workers).map(sample, tasks))
    os.makedirs(out_dir, exist_ok=True)
    sft = [r for s, _ in res for r in s]
    dpo = [r for _, d in res for r in d]
    for name, rows in (("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            for r in rows:
                assert r["family"] in train          # guard: no held-out leakage
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"train_families": train, "heldout_families": held, "train_tasks": len(tasks), "k": k,
            "sft_rows": len(sft), "dpo_pairs": len(dpo), "train_seed": TRAIN_SEED, "heldout_seed": HELDOUT_SEED}
    json.dump(meta, open(os.path.join(out_dir, "split.json"), "w"), indent=2)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--families", required=True)
    b.add_argument("--train-frac", type=float, default=0.5)
    b.add_argument("--k", type=int, default=4)
    b.add_argument("--n-tasks", type=int, default=30)
    b.add_argument("--max-calls", type=int, default=3000)
    b.add_argument("--heldout", default="", help="comma-separated held-out families (pre-registered split), or 'none' to collect for all")
    b.add_argument("--out", default="state/wl")
    a = ap.parse_args()
    if a.cmd == "build":
        import threading
        import adaption
        from code_curriculum import CodeCurriculum
        from model_port import AdaptionModel
        from reassess_families import complete_call
        client, name = adaption.Adaption(timeout=900, max_retries=2), AdaptionModel().model
        lock, used = threading.Lock(), [0]
        def sample_fn(t):              # complete replies only: re-ask while incomplete (run 47310563538)
            with lock:
                if used[0] >= a.max_calls:
                    return ""
                used[0] += 3
            rows = complete_call(client, name, t)
            with lock:
                used[0] -= 3 - len(rows)
            return rows[-1]["text"] if rows[-1]["has_code"] else ""
        fams = CodeCurriculum(model=None, path=a.families).load().families
        held = [] if a.heldout == "none" else ([x for x in a.heldout.split(",") if x] or None)
        meta = build(sample_fn, fams, a.train_frac, a.k, a.n_tasks, a.out, heldout=held)
        meta["model_calls_upper_bound"] = used[0]
        print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
