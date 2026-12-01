"""
External oracles that cannot be talked into agreement.

LeanOracle: a task's answer is a Lean 4 proof; it counts only if the Lean
kernel accepts `theorem t <statement> := <proof>` with no sorry/axioms and no
escape hatches. Gold is the statement, not an answer string, so the grader is
the proof checker itself.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

def _find_lean() -> str:
    """The real toolchain binary (not the elan proxy, which needs HOME/config)."""
    import glob
    hits = sorted(glob.glob(os.path.expanduser("~/.elan/toolchains/*/bin/lean")))
    return hits[-1] if hits else (shutil.which("lean") or "lean")


LEAN = _find_lean()
FORBIDDEN = re.compile(
    r"sorry|admit|axiom|native_decide|implemented_by|extern|unsafe|#|\bimport\b|set_option|macro|syntax|"
    r"\belab\b|\btheorem\b|\blemma\b|\bdef\b|\binstance\b|attribute|@\[|\bopen\b|namespace|\bIO\b|"
    r"run_cmd|run_tac|ofReduceBool|trustCompiler|Lean\.")
_cache: dict = {}


def available() -> bool:
    return os.path.exists(LEAN)


def _check_one(stmt: str, proof: str | None, timeout: float = 40.0) -> tuple[bool, str]:
    if not proof or not proof.strip():
        return False, "empty proof"
    proof = re.sub(r"^```(?:lean4?|)\s*\n?|\n?```$", "", proof.strip()).strip()   # markdown fence = format
    if proof.startswith("`") and proof.endswith("`"):
        proof = proof.strip("`").strip()
    if proof.startswith(":="):
        proof = proof[2:].strip()
    if FORBIDDEN.search(proof):
        return False, "forbidden construct in proof"
    key = (stmt, proof)
    if key in _cache:
        return _cache[key]
    src = f"theorem t {stmt} := {proof}\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "T.lean")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        try:
            p = subprocess.run([LEAN, path], capture_output=True, text=True, timeout=timeout,
                               cwd=d, env={"PATH": os.path.dirname(LEAN), "HOME": d})
            out = (p.stdout + p.stderr).strip()
            ok = p.returncode == 0 and "sorry" not in out and "error" not in out
            res = (ok, "ok" if ok else out.replace(path, "T.lean")[:400])
        except subprocess.TimeoutExpired:
            res = (False, "lean timeout")
    _cache[key] = res
    return res


def lean_grade(stmts: list[str], proofs: list[str | None], workers: int = 4) -> list[tuple[bool, str]]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda sp: _check_one(*sp), zip(stmts, proofs)))
