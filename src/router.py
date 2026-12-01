"""
Stage 5: robust skill use — routing free-form tasks to learned skills.

Learned skills recognise their task family with a literal pattern, so a
paraphrased request ("hey, how many inversions does this list have: ...")
silently falls back to the weaker direct-reasoning path. The Router asks the
base model, in one short call, to rewrite a request into the canonical format
of a known skill, copying all data. The rewrite is accepted only if:

  - the named family has a skill and that skill actually fires on the rewrite;
  - DATA PRESERVATION: the rewrite's data (quoted strings, integers) equals the
    request's data, ignoring tokens present in every instance of the format
    (e.g. coin 1) — nothing invented, nothing dropped.

Otherwise the task falls back to the model. The answer always comes from the
verified skill, never from the router's own text.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from task_families import sample

ROUTER = """You route user requests to verified skills. Each skill accepts tasks in ONE exact format.
Each format is a template shown with one example: the data values (numbers, strings, list
lengths, sizes) vary freely between tasks. If the request asks for the same kind of computation
as one of the formats, rewrite it into that format with the REQUEST's data, copying every number
and string EXACTLY (no changes, no additions, nothing dropped).
Reply with exactly two lines:
FAMILY: <family name>
TASK: <the request rewritten in that family's format>
If no format matches exactly, reply with: NONE"""

_Q = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_INT = re.compile(r"(?<![\w.])\d+(?!\w|\.\d)")


def data_tokens(text: str) -> Counter:
    """Quoted strings and standalone integers outside quotes, as a multiset."""
    quoted = [a or b for a, b in _Q.findall(text)]
    rest = _Q.sub(" ", text)
    return Counter(["q:" + s for s in quoted] + ["n:" + n for n in _INT.findall(rest)])


def template_constants(family: str, k: int = 6) -> Counter:
    """Tokens present in every sample of a family: part of the format, not data."""
    toks = [data_tokens(t) for t, _ in sample(family, k, seed=424242)]
    common = toks[0]
    for c in toks[1:]:
        common = common & c
    return common


@dataclass
class Router:
    model: object
    library: object                       # ProgramSkillLibrary
    instructions: str = ROUTER            # periphery: may be evolved (src/evolution.py)
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.families = sorted({s.family for s in self.library.skills})
        self.examples = {f: sample(f, 1, seed=0)[0][0] for f in self.families}
        self.constants = {f: template_constants(f) for f in self.families}

    def prompt(self, task: str) -> list:
        fmts = "\n".join(f"- {f}: {self.examples[f]}" for f in self.families)
        return [{"role": "user", "content": f"Formats:\n{fmts}\n\nRequest:\n{task}"}]

    def route(self, task: str) -> tuple[str | None, str | None, str]:
        """Return (family, canonical_task, reason). family=None means fall back."""
        out = self.model.generate(self.instructions, self.prompt(task)) or ""
        fm = re.search(r"FAMILY:\s*([a-z0-9_]+)", out)
        tm = re.search(r"TASK:\s*(.+)", out, re.DOTALL)
        if not fm or not tm:
            return None, None, "router: none"
        fam, canon = fm.group(1), tm.group(1).strip()
        if fam not in self.families:
            return None, None, f"router: unknown family {fam}"
        consts = self.constants[fam]
        got = data_tokens(canon) - consts
        want = data_tokens(task) - consts
        if got != want:
            return None, None, "data not preserved"
        return fam, canon, "ok"

    def solve_batch(self, tasks: list[str], workers: int = 1) -> list[str | None]:
        if workers > 1 and len(tasks) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as ex:
                routed = list(ex.map(self.route, tasks))
        else:
            routed = [self.route(t) for t in tasks]
        canon = [c for _, c, _ in routed if c is not None]
        picks = iter(self.library.solve_batch(canon)) if canon else iter(())
        out = []
        for task, (fam, c, why) in zip(tasks, routed):
            ans = None
            if c is not None:
                ans, skill = next(picks)
                if ans is None or not skill.startswith(fam + "@"):
                    why, ans = "skill did not fire on rewrite", None
            self.events.append({"task": task, "family": fam, "canonical": c, "reason": why,
                                "answered": ans is not None})
            out.append(ans)
        return out


@dataclass
class RouterChain:
    """Cheapest router first (e.g. a distilled local model), then stronger ones
    only for requests the previous router could not route verifiably."""
    routers: list
    events: list = field(default_factory=list)
    used: dict = field(default_factory=dict)      # router index -> requests answered

    def solve_batch(self, tasks: list[str], workers: int = 1) -> list[str | None]:
        out: list[str | None] = [None] * len(tasks)
        todo = list(range(len(tasks)))
        for k, r in enumerate(self.routers):
            if not todo:
                break
            got = r.solve_batch([tasks[i] for i in todo], workers=workers)
            for i, a in zip(todo, got):
                out[i] = a
                if a is not None:
                    self.used[k] = self.used.get(k, 0) + 1
            self.events.extend(r.events[-len(todo):])
            todo = [i for i in todo if out[i] is None]
        return out
