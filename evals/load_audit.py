"""
Load audit: how many first attempts fail only because of the sandbox's import whitelist / annotations?

Run 47208100959 showed that most failures of the final code were "does not load". src/sandbox.py allows a fixed
set of imports; e.g. "from typing import List" is rejected. run_tests reports the reason, so a repair loop can
fix it, which would make part of the "repair" gain a sandbox artefact rather than better spec understanding.
For every task: one direct attempt; record the static-check reason, the hidden-test grade, and the grade of the
same code after a purely mechanical normalisation (drop typing / __future__ imports and all annotations; nothing
else changes). Saves the codes for re-analysis.

    python evals/load_audit.py --out out/load_audit.json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from sandbox import static_check                 # noqa: E402
from self_verify import SYSTEM                   # noqa: E402

SETS = [("docs/results/transfer/code_families_6.json", 500, 12),
        ("docs/results/active_query/families_residual2.json", 7000, 40),
        ("docs/results/active_query/families_residual2.json", 9000, 40)]


def normalise(code):
    """Drop typing/__future__ imports and all annotations. Returns None if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    class T(ast.NodeTransformer):
        def visit_ImportFrom(self, n):
            return None if (n.module or "").split(".")[0] in ("typing", "__future__") else n
        def visit_Import(self, n):
            n.names = [a for a in n.names if a.name.split(".")[0] != "typing"]
            return n if n.names else None
        def visit_arg(self, n):
            n.annotation = None
            return n
        def visit_FunctionDef(self, n):
            n.returns = None
            self.generic_visit(n)
            return n
        def visit_AnnAssign(self, n):
            return ast.Assign(targets=[n.target], value=n.value, lineno=n.lineno) if n.value is not None else None
    tree = ast.fix_missing_locations(T().visit(tree))
    return ast.unparse(tree)


def audit_one(model, t):
    code = extract_code(model.generate(SYSTEM, [{"role": "user", "content": t["task"]}]) or "")
    chk = static_check(code, required=(t["fn"],)) if code else None
    hid = run_tests(code, t["fn"], t["hidden"])
    norm = normalise(code) if code else None
    hid_n = run_tests(norm, t["fn"], t["hidden"]) if norm else hid
    return {"template": t["template"], "static_ok": bool(chk and chk.ok), "reason": chk.reason if chk else "no code",
            "pass": hid["passed"] == hid["total"], "pass_normalised": hid_n["passed"] == hid_n["total"], "code": code}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaption"], default="adaption")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=400)
    ap.add_argument("--out", default="out/load_audit.json")
    a = ap.parse_args()
    from code_curriculum import CodeCurriculum
    from model_port import AdaptionModel, BudgetedModel
    model = BudgetedModel(AdaptionModel(), max_calls=a.max_calls)
    pool = ThreadPoolExecutor(a.workers)
    res = {}
    for path, seed, n in SETS:
        cur = CodeCurriculum(model=model, path=path).load()
        tasks = [f.make_task(seed + i) for f in cur.families for i in range(n)]
        rows = list(pool.map(lambda t: audit_one(model, t), tasks))
        key = f"{os.path.basename(path)}@{seed}"
        reasons = {}
        for r in rows:
            if not r["static_ok"]:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        fam = {}
        for r in rows:
            d = fam.setdefault(r["template"], [0, 0, 0]); d[0] += r["pass"]; d[1] += r["pass_normalised"]; d[2] += 1
        res[key] = {"n": len(rows), "pass": sum(r["pass"] for r in rows) / len(rows),
                    "pass_normalised": sum(r["pass_normalised"] for r in rows) / len(rows),
                    "static_fail": sum(not r["static_ok"] for r in rows), "reasons": reasons,
                    "per_family_pass_normalised_n": fam, "rows": rows}
        print(f"{key}: direct {res[key]['pass']:.0%} | after mechanical normalisation {res[key]['pass_normalised']:.0%}"
              f" | static failures {res[key]['static_fail']}/{len(rows)} {reasons} | {fam}", flush=True)
    res["_meta"] = {"model_calls": model.calls, "model_failures": getattr(model.inner, "failures", None)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
