"""
Evaluate a candidate and a champion adapter (AutoScientist run ids) on one
family. Used by the adapter-eval GitHub workflow (one job per family, in
parallel); `adapter_decide.py` then merges the per-family results.

    python evals/adapter_pair_eval.py --candidate-run <id> --champion-run <id> --family digit_sum --out r.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autodistill import register_known_families  # noqa: E402
from distill import download, evaluate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-run", required=True)
    ap.add_argument("--champion-run", default="")
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    register_known_families()   # model-proposed families need their generators
    res = {"family": a.family, "n": a.n}
    arms = [("candidate", a.candidate_run), ("champion", a.champion_run or None)]
    for name, run in arms:
        path = None
        if run:
            path = os.path.join("adapters", name)
            if not os.path.exists(os.path.join(path, "adapter_model.safetensors")):
                download(run, path)
        res[name] = evaluate(a.base, path, a.n, None, [a.family])   # champion None -> base model
        res[name + "_run"] = run or "base-model"
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
