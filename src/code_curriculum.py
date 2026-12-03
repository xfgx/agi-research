"""
Stage 11: a curriculum that searches for coding tasks the model actually fails.

The base model proposes a NEW coding task family as code:

    FN = "name"
    SPEC = "def name(...) -> ...: precise description"
    def reference(...): ...            # the oracle
    def gen_args(rng, hard): ...       # random JSON-serialisable argument tuple

Admission (all run in the sandbox; nothing is taken on trust):
  VALID       loads, deterministic per seed, JSON outputs, >= 80% distinct inputs,
              hard inputs larger than easy ones
  NOVEL       new function name and low spec overlap with existing templates
  GROUNDED    an INDEPENDENT solution written by the model from SPEC + public
              examples agrees with the reference on easy hidden tests
              (two routes agree -> the reference can be trusted on easy inputs)
  HARD        on hard inputs, k independent solutions are tried; the family is a
              blind spot only if at least one FAILS while at least one AGREES with
              the reference ("corroborated difficulty": the reference is backed by an
              independent solution, so the failures are the model's, not the oracle's)

Admitted families become ordinary coding templates for code_learning, nightly, etc.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict

from codetasks import HARD_TEMPLATES, TEMPLATES, run_tests
from learner import extract_code
from sandbox import _spawn, static_check

PROPOSER = """You design new Python coding tasks for an AI that learns from its mistakes. Propose ONE task
family whose specification is short and exact but easy to get subtly wrong: unusual rules, tricky
edge cases, precise tie-breaking, off-by-one traps, state machines, simulations. It must NOT be a
standard textbook function. Reply with exactly one python code block defining:
  FN = "<function name>"
  SPEC = "def <function name>(<typed args>) -> <type>: <precise description of the behaviour>"
  def reference(<args>): ...        # a correct implementation (the oracle)
  def gen_args(rng, hard): ...      # returns a tuple of JSON-serialisable arguments;
                                    # rng is random.Random; hard=True must give larger / nastier inputs
Standard library only; no I/O; no names starting with underscore."""

CODER = "You are an expert Python programmer. Follow the requested output format exactly."

_TPL_RUNNER = r'''
import json, sys, random, copy
req = json.loads(sys.stdin.read())
try:
    ns = {}
    exec(compile(req["code"], "<family>", "exec"), ns)
    ref, gen = ns["reference"], ns["gen_args"]
    jobs = []
    for seed, hard, n in req["jobs"]:
        rng = random.Random(seed)
        rows = []
        for _ in range(n):
            args = list(gen(rng, hard))
            exp = ref(*copy.deepcopy(args))
            rows.append([json.loads(json.dumps(args)), json.loads(json.dumps(exp))])
        jobs.append(rows)
    meta = {"FN": ns.get("FN"), "SPEC": ns.get("SPEC")}
    sys.stdout.write(json.dumps({"error": None, "jobs": jobs, "meta": meta}))
except Exception as e:
    sys.stdout.write(json.dumps({"error": "%s: %s" % (type(e).__name__, str(e)[:200]), "jobs": None}))
'''


def run_family(code, jobs, timeout=30.0):
    chk = static_check(code, required=("reference", "gen_args"))
    if not chk.ok:
        return {"error": "static: " + chk.reason, "jobs": None}
    res = _spawn(_TPL_RUNNER, {"code": code, "jobs": [list(j) for j in jobs]}, timeout)
    return res or {"error": "runtime: crash/timeout", "jobs": None}


def _tok(s):
    return set(re.findall(r"[a-z]{3,}", s.lower()))


def existing_specs():
    import random
    out = []
    for t in TEMPLATES + HARD_TEMPLATES:
        name, spec, _, _ = t(random.Random(0))
        out.append((name, spec))
    return out


def task_text(fn, spec, public):
    shown = "\n".join(f"  {fn}({', '.join(map(repr, a))}) == {e!r}" for a, e in public)
    return (f"Write a Python function.\n{spec}\nExamples:\n{shown}\n"
            "Reply with only one python code block defining the function (standard library only).")


@dataclass
class CodeFamily:
    name: str
    fn: str
    spec: str
    code: str
    checks: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def make_task(self, seed: int, hard: bool = True, n_public=5, n_hidden=25):
        res = run_family(self.code, [(f"{self.name}:{seed}:pub", False, n_public),
                                     (f"{self.name}:{seed}:he", False, n_hidden // 2),
                                     (f"{self.name}:{seed}:hh", hard, n_hidden - n_hidden // 2)])
        if res["jobs"] is None:
            raise RuntimeError(res["error"])
        pub, he, hh = res["jobs"]
        return {"template": self.name, "fn": self.fn, "task": task_text(self.fn, self.spec, pub),
                "public": pub, "hidden": he + hh}


@dataclass
class CodeCurriculum:
    model: object
    path: str | None = None
    k_hard: int = 3
    workers: int = 8
    families: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def load(self):
        if self.path and os.path.exists(self.path):
            self.families = [CodeFamily(**d) for d in json.load(open(self.path, encoding="utf-8"))]
        return self

    def save(self):
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump([asdict(f) for f in self.families], open(self.path, "w", encoding="utf-8"), indent=2,
                      ensure_ascii=False)

    def solve(self, task):
        out = self.model.generate(CODER, [{"role": "user", "content": task["task"]}]) or ""
        return extract_code(out)

    def validate(self, code: str) -> tuple[CodeFamily | None, str]:
        res = run_family(code, [("v:a", False, 30), ("v:a", False, 30), ("v:b", True, 30)])
        if res["jobs"] is None:
            return None, f"invalid: {res['error']}"
        easy, again, hard = res["jobs"]
        fn, spec = res["meta"]["FN"], res["meta"]["SPEC"]
        if not (isinstance(fn, str) and isinstance(spec, str) and re.fullmatch(r"[a-z_][a-z0-9_]*", fn or "")):
            return None, "FN / SPEC missing or malformed"
        if easy != again:
            return None, "not deterministic for a fixed seed"
        distinct = len({json.dumps(a) for a, _ in easy}) / len(easy)
        if distinct < 0.8:
            return None, f"inputs not diverse ({distinct:.0%} distinct)"
        if sum(len(json.dumps(a)) for a, _ in hard) <= sum(len(json.dumps(a)) for a, _ in easy):
            return None, "hard inputs are not larger than easy ones"
        names = {n for n, _ in existing_specs()} | {f.fn for f in self.families}
        if fn in names:
            return None, f"function name {fn!r} already used"
        for n, s in existing_specs() + [(f.fn, f.spec) for f in self.families]:
            a, b = _tok(spec), _tok(s)
            if a and len(a & b) / len(a | b) > 0.5:
                return None, f"too similar to existing task {n!r}"
        name = re.sub(r"[^a-z0-9_]", "_", fn)[:40]
        fam = CodeFamily(name=name, fn=fn, spec=spec, code=code,
                         provenance={"code_sha256": hashlib.sha256(code.encode()).hexdigest()[:16]})
        # GROUNDED: an independent solution must agree with the reference on easy inputs
        g = fam.make_task(seed=1, hard=False)
        sol = self.solve(g)
        easy_only = g["hidden"][:12]
        gr = run_tests(sol, fn, easy_only)
        if gr["passed"] < gr["total"]:
            return None, (f"not grounded: independent solution agrees on {gr['passed']}/{gr['total']} easy cases "
                          f"({gr['error'] or 'answers differ'})")
        # HARD: corroborated difficulty on hard inputs
        tasks = [fam.make_task(seed=100 + i, hard=True) for i in range(self.k_hard)]
        with ThreadPoolExecutor(self.workers) as ex:
            sols = list(ex.map(self.solve, tasks))
        passes = [run_tests(s, fn, t["hidden"])["passed"] == len(t["hidden"]) for s, t in zip(sols, tasks)]
        fam.checks = {"distinct": distinct, "grounded_easy": f"{gr['passed']}/{gr['total']}",
                      "hard_pass": f"{sum(passes)}/{len(passes)}"}
        if all(passes):
            return None, f"not a blind spot: solved {sum(passes)}/{len(passes)} hard tasks"
        if not any(passes):
            return None, "uncorroborated: no independent solution agrees with the reference on hard inputs"
        return fam, "ok"

    def propose(self, target=3, max_attempts=8):
        msgs = [{"role": "user", "content": self._prompt()}]
        new = []
        for attempt in range(1, max_attempts + 1):
            if len(new) >= target:
                break
            out = self.model.generate(PROPOSER, msgs) or ""
            msgs.append({"role": "assistant", "content": out})
            code = extract_code(out)
            fam, why = (None, "no code block") if not code else self.validate(code)
            if fam:
                fam.provenance["attempt"] = attempt
                self.families.append(fam)
                self.save()
                new.append(fam)
                self.events.append({"event": "accept", "fn": fam.fn, "attempt": attempt, "checks": fam.checks})
                fb = f"Accepted. Propose another, different task family.\n{self._prompt()}"
            else:
                spec = re.search(r'SPEC\s*=\s*["\'](.{0,200})', code or "")
                self.events.append({"event": "reject", "attempt": attempt, "reason": why,
                                    "spec": spec.group(1) if spec else ""})
                fb = f"Rejected: {why}. Propose a corrected or different task family.\n{self._prompt()}"
            msgs.append({"role": "user", "content": fb})
        return new

    def _prompt(self):
        lines = [f"- {n}: {s[:140]}" for n, s in existing_specs() + [(f.fn, f.spec) for f in self.families]]
        out = "Existing tasks (do NOT duplicate):\n" + "\n".join(lines)
        # Difficulty steering: show what actually turned out to be hard vs too easy for you.
        if self.families:
            out += ("\n\nThese families were CONFIRMED HARD for you (independent attempts disagreed on large inputs); "
                    "aim for this kind of difficulty: subtle state that evolves over steps, rules whose meaning depends "
                    "on timing or on the current size, and easy-to-miss edge cases:\n"
                    + "\n".join(f"- {f.fn} ({f.checks.get('hard_pass', '?')} hard tasks solved)" for f in self.families))
        easy = [e.get("spec", "") for e in self.events if e.get("reason", "").startswith("not a blind spot")]
        if easy:
            out += ("\n\nThese proposals were TOO EASY (you solved every hard instance); avoid this kind:\n"
                    + "\n".join(f"- {x[:120]}" for x in easy[-6:]))
        return out + "\nPropose one new task family."
