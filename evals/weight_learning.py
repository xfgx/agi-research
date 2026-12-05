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


def assemble(data_dir, heldout, out_dir):
    """Training files for one pre-registered split: drop every held-out family; drop DPO pairs whose rejected reply
    contains no code (an empty, incomplete reply is not a meaningful 'worse answer')."""
    os.makedirs(out_dir, exist_ok=True)
    stats = {}
    for name in ("sft.jsonl", "dpo.jsonl"):
        rows = [json.loads(l) for l in open(os.path.join(data_dir, name), encoding="utf-8")]
        keep = [r for r in rows if r["family"] not in heldout and (name == "sft.jsonl" or extract_code(r["rejected"]))]
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            for r in keep:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = len(keep)
    json.dump({"heldout_families": sorted(heldout), **stats}, open(os.path.join(out_dir, "split.json"), "w"), indent=2)
    return stats


def launch(out_dir, model, method, iterations):
    """Start one AutoScientist run (paid). SFT: prompt/completion; alignment: chosen/rejected preference pairs."""
    import adaption
    c = adaption.Adaption(timeout=300)
    if method == "instruction":
        ds = c.datasets.upload_file(os.path.join(out_dir, "sft.jsonl"), name="wl-sft", processing_mode="raw",
                                    column_mapping={"prompt": "prompt", "completion": "completion"})
    else:
        ds = c.datasets.upload_file(os.path.join(out_dir, "dpo.jsonl"), name="wl-dpo", processing_mode="raw",
                                    column_mapping={"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"})
    c.datasets.wait_for_completion(ds.dataset_id)
    run = c.autoscientist.create(dataset_id=ds.dataset_id, model=model, training_method=method,
                                 max_iterations=iterations, idempotency_key=f"wl-{method}-{ds.dataset_id}")
    print(json.dumps({"dataset": ds.dataset_id, "run": run.id, "status": run.status, "model": model}), flush=True)
    return run.id


def wait(run_id, max_hours=5.5, every=60):
    """Poll an AutoScientist run until it is terminal; print the final status. Exit code 0 only on success."""
    import time
    import adaption
    c = adaption.Adaption(timeout=300)
    t0 = time.time()
    while True:
        d = c.autoscientist.get(run_id).model_dump()
        print({k: d.get(k) for k in ("status", "iterations_completed", "best_win_rate", "download_available",
                                     "error")}, flush=True)
        if d["status"] in ("succeeded", "failed", "cancelled") or time.time() - t0 > max_hours * 3600:
            return d["status"] == "succeeded" and d.get("download_available")
        time.sleep(every)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--families", required=True)
    b.add_argument("--train-frac", type=float, default=0.5)
    b.add_argument("--k", type=int, default=4)
    b.add_argument("--n-tasks", type=int, default=30)
    b.add_argument("--max-calls", type=int, default=3000)
    s2 = sub.add_parser("assemble")
    s2.add_argument("--data", required=True)
    s2.add_argument("--heldout", required=True)
    s2.add_argument("--out", required=True)
    s3 = sub.add_parser("launch")
    s3.add_argument("--dir", required=True)
    s3.add_argument("--model", required=True)
    s3.add_argument("--method", choices=["instruction", "alignment"], default="instruction")
    s3.add_argument("--iterations", type=int, default=1)
    s3.add_argument("--run-id-file", default=None)
    s4 = sub.add_parser("wait")
    s4.add_argument("--run", required=True)
    b.add_argument("--heldout", default="", help="comma-separated held-out families (pre-registered split), or 'none' to collect for all")
    b.add_argument("--out", default="state/wl")
    a = ap.parse_args()
    if a.cmd == "assemble":
        print(assemble(a.data, set(a.heldout.split(",")), a.out))
        return 0
    if a.cmd == "launch":
        rid = launch(a.dir, a.model, a.method, a.iterations)
        if a.run_id_file:
            open(a.run_id_file, "w").write(rid)
        return 0
    if a.cmd == "wait":
        return 0 if wait(a.run) else 1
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
