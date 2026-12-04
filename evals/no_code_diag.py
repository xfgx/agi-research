"""
Why do first attempts contain NO code? (load audit, run 47301831165: almost every direct failure was "no code".)

One direct call per task with the response metadata recorded: status, incomplete reason, output tokens (+ details),
output length, whether a code fence opens / closes, and the last 300 characters. Two arms on the same tasks:
default output budget vs --max-output-tokens. Saves raw replies for re-analysis.

    python evals/no_code_diag.py --out out/no_code.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from self_verify import SYSTEM                   # noqa: E402


def classify(text, status):
    if status == "incomplete":
        return "incomplete"
    if not text or not text.strip():
        return "empty"
    if text.startswith("ERROR:"):
        return "api_error"
    if "```" not in text:
        return "no_fence"
    if text.count("```") % 2 == 1:
        return "unclosed_fence"
    return "fenced"


def call(client, model, t, max_tokens):
    extra = {"max_output_tokens": max_tokens} if max_tokens else {}
    try:
        r = client.responses.create(model=model, instructions=SYSTEM,
                                    input=[{"role": "user", "content": t["task"]}], **extra)
        text, status = r.output_text or "", getattr(r, "status", None)
        inc = getattr(getattr(r, "incomplete_details", None), "reason", None)
        u = getattr(r, "usage", None)
        out_tok = getattr(u, "output_tokens", None)
        details = getattr(u, "output_tokens_details", None)
    except Exception as e:                                   # recorded, never raised
        text, status, inc, out_tok, details = f"ERROR: {type(e).__name__}", "error", None, None, None
    code = extract_code(text)
    hid = run_tests(code, t["fn"], t["hidden"])
    return {"template": t["template"], "status": status, "incomplete_reason": inc, "output_tokens": out_tok,
            "output_tokens_details": details, "chars": len(text), "kind": classify(text, status),
            "has_code": bool(code), "pass": hid["passed"] == hid["total"], "tail": text[-300:], "text": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--families", default="docs/results/active_query/families_residual2.json")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-output-tokens", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="out/no_code.json")
    a = ap.parse_args()
    import adaption
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel
    model_name = AdaptionModel().model
    client = adaption.Adaption(timeout=600, max_retries=2)
    fams = CodeCurriculum(model=None, path=a.families).load().families
    tasks = [f.make_task(a.seed + i) for f in fams for i in range(a.n)]
    pool = ThreadPoolExecutor(a.workers)
    res = {"_meta": {"model": model_name, "tasks": len(tasks), "seed": a.seed}}
    for arm, mt in (("default", None), (f"max_output_tokens={a.max_output_tokens}", a.max_output_tokens)):
        rows = list(pool.map(lambda t: call(client, model_name, t, mt), tasks))
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        toks = sorted(r["output_tokens"] for r in rows if isinstance(r["output_tokens"], int))
        res[arm] = {"pass": sum(r["pass"] for r in rows) / len(rows), "has_code": sum(r["has_code"] for r in rows),
                    "kinds": kinds, "output_tokens_median": toks[len(toks) // 2] if toks else None,
                    "output_tokens_max": toks[-1] if toks else None, "rows": rows}
        print(f"{arm}: pass {res[arm]['pass']:.0%} | with code {res[arm]['has_code']}/{len(rows)} | {kinds} | "
              f"output tokens median {res[arm]['output_tokens_median']} max {res[arm]['output_tokens_max']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
