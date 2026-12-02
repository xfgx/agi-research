"""
Sandbox for executing model-written skill programs.

Two layers:
1. Static AST check (cheap, fail-closed): only an allowlist of pure stdlib
   imports, no dunder/underscore attribute access, no I/O / reflection builtins.
2. Process isolation: a fresh `python -I -S` subprocess with an EMPTY environment
   (so no API keys can leak), a temp cwd, CPU/memory/file-size rlimits and a
   wall-clock timeout.

This is a research-grade sandbox, not a hardened security boundary. For
untrusted code at scale, run it inside a container/nsjail without network.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ALLOWED_IMPORTS = {
    "re", "math", "string", "itertools", "collections", "functools",
    "fractions", "decimal", "statistics", "operator",
}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "input", "breakpoint",
    "memoryview", "help", "exit", "quit", "dir", "type", "object",
}
MAX_CODE_CHARS = 8000


@dataclass
class CheckResult:
    ok: bool
    reason: str = ""


def static_check(code: str, required: tuple[str, ...] = ("applies", "solve")) -> CheckResult:
    if len(code) > MAX_CODE_CHARS:
        return CheckResult(False, "code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return CheckResult(False, f"syntax error: {e.msg} (line {e.lineno})")
    defined = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return CheckResult(False, f"import not allowed: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                return CheckResult(False, f"import not allowed: {node.module}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return CheckResult(False, f"private attribute access: {node.attr}")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return CheckResult(False, f"forbidden name: {node.id}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return CheckResult(False, "global/nonlocal not allowed")
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)
    for fn in required:
        if fn not in defined:
            return CheckResult(False, f"missing function: {fn}()")
    return CheckResult(True, "ok")


# Runs inside the child process. Reads {"skills": [code...], "tasks": [...]} on
# stdin and prints, per skill, per task: [applies: bool, output: str|None].
_RUNNER = r'''
import json, sys
req = json.loads(sys.stdin.read())
LIB = {}
for fam, code in (req.get("library") or {}).items():
    ns = {}
    try:
        exec(compile(code, "<lib:%s>" % fam, "exec"), ns)
        LIB[fam] = ns
    except Exception:
        pass
DEPTH = [0]
def call(family, task):
    """Run a verified library skill on a task in that family's exact format."""
    ns = LIB.get(family)
    if ns is None:
        raise ValueError("unknown skill family: %s" % family)
    if not ns["applies"](task):
        raise ValueError("task not in the format of skill %s" % family)
    if DEPTH[0] > 4:
        raise RecursionError("skill call depth")
    DEPTH[0] += 1
    try:
        return str(ns["solve"](task))
    finally:
        DEPTH[0] -= 1
for ns in LIB.values():
    ns["call"] = call
out = []
for code in req["skills"]:
    ns = {"call": call}
    try:
        exec(compile(code, "<skill>", "exec"), ns)
        applies, solve = ns["applies"], ns["solve"]
    except Exception as e:
        out.append({"error": "load: %s" % type(e).__name__, "rows": None})
        continue
    rows = []
    for t in req["tasks"]:
        try:
            a = bool(applies(t))
        except Exception:
            a = False
        ans = None
        if a:
            try:
                ans = str(solve(t))[:500]
            except Exception as e:
                ans = None
        rows.append([a, ans])
    out.append({"error": None, "rows": rows})
sys.stdout.write(json.dumps(out))
'''


def _limits():  # pragma: no cover - runs in child
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def run_skills(codes: list[str], tasks: list[str], timeout: float = 10.0,
               library: dict | None = None) -> list[dict]:
    """Run each skill's applies/solve over every task in one isolated process.
    Returns one {"error", "rows"} entry per skill. Codes failing the static
    check are not executed. `library` ({family: code}, already verified) is
    loaded too, and every skill may use `call(family, task)` to reuse it."""
    results: list[dict | None] = [None] * len(codes)
    runnable, idx = [], []
    for i, c in enumerate(codes):
        chk = static_check(c)
        if chk.ok:
            runnable.append(c)
            idx.append(i)
        else:
            results[i] = {"error": "static: " + chk.reason, "rows": None}
    if runnable:
        parsed = _spawn(_RUNNER, {"skills": runnable, "tasks": tasks, "library": library or {}}, timeout)
        for j, i in enumerate(idx):
            results[i] = parsed[j] if parsed else {"error": "runtime: crash/timeout", "rows": None}
    return results  # type: ignore[return-value]


DOCKER_IMAGE = "python:3.11-slim"


def _docker_cmd(runner: str) -> list[str]:
    """Stronger isolation: no network, read-only FS, no capabilities, nobody user."""
    return ["docker", "run", "--rm", "-i", "--network", "none", "--memory", "512m", "--cpus", "1",
            "--pids-limit", "64", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            DOCKER_IMAGE, "python", "-I", "-S", "-c", runner]


def _spawn(runner: str, request: dict, timeout: float):
    """Run `runner` in an isolated child; return its parsed JSON stdout or None.
    SANDBOX_BACKEND=docker uses a locked-down container instead of a subprocess."""
    if os.environ.get("SANDBOX_BACKEND") == "docker":
        try:
            p = subprocess.run(_docker_cmd(runner), input=json.dumps(request), capture_output=True,
                               text=True, timeout=timeout + 20)
            return json.loads(p.stdout) if p.returncode == 0 else None
        except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
            return None
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-S", "-c", runner],
                input=json.dumps(request), capture_output=True, text=True,
                timeout=timeout, cwd=cwd, env={},
                preexec_fn=_limits if os.name == "posix" else None,
            )
            return json.loads(p.stdout) if p.returncode == 0 else None
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            return None


# Runs a model-written task generator: generate(rng, hard) -> (task, answer).
_GEN_RUNNER = r'''
import json, sys, random
req = json.loads(sys.stdin.read())
try:
    ns = {}
    exec(compile(req["code"], "<family>", "exec"), ns)
    gen = ns["generate"]
    jobs = []
    for seed, hard, n in req["jobs"]:
        rng = random.Random(seed)
        rows = []
        for _ in range(n):
            t, a = gen(rng, hard)
            rows.append([str(t)[:600], str(a)[:300]])
        jobs.append(rows)
    sys.stdout.write(json.dumps({"error": None, "jobs": jobs}))
except Exception as e:
    sys.stdout.write(json.dumps({"error": "%s: %s" % (type(e).__name__, str(e)[:200]), "jobs": None}))
'''


def run_generator(code: str, jobs: list[tuple[str, bool, int]], timeout: float = 10.0) -> dict:
    """Run a family generator for each (seed, hard, n) job in one isolated
    process. Returns {"error", "jobs": [[(task, answer), ...], ...]}."""
    chk = static_check(code, required=("generate",))
    if not chk.ok:
        return {"error": "static: " + chk.reason, "jobs": None}
    res = _spawn(_GEN_RUNNER, {"code": code, "jobs": [list(j) for j in jobs]}, timeout)
    if res is None:
        return {"error": "runtime: crash/timeout", "jobs": None}
    if res["jobs"] is not None:
        res["jobs"] = [[tuple(r) for r in rows] for rows in res["jobs"]]
    return res
