"""
Constitution: the immutable core vs. the plastic periphery.

The self-improving parts of the system (skills, curriculum, routing prompts,
evolved configurations, distilled adapters) may change freely, but only inside
the PERIPHERY. The CORE (sandbox, acceptance gate, oracles and held-out
evaluation splits, and this file) is sealed by hash. Every pipeline verifies
the seal before running. A change to the core requires an explicit human
re-seal (`python src/constitution.py seal --i-am-human`). The system never
re-seals itself.

Invariants enforced at runtime:
  - gate threshold >= MIN_GATE_THRESHOLD, no-regression check always on;
  - sandboxed code gets an empty environment (no secrets);
  - periphery configs may only set whitelisted keys within bounds.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCK = os.path.join(ROOT, "constitution.lock.json")
CORE_FILES = [
    "src/constitution.py",   # this file
    "src/sandbox.py",        # isolation of model-written code
    "src/learner.py",        # acceptance gate (threshold, no-regression, train-only feedback)
    "src/task_families.py",  # ground-truth oracles + seeds
    "src/router.py",         # data-preservation check
    "src/oracles.py",        # formal oracle (Lean kernel)
]
MIN_GATE_THRESHOLD = 0.95
HELD_OUT_SEEDS = (1000, 2000, 3000)   # evaluation splits the learner may never train on

# Periphery: what self-modification (forks, evolution) may change, with bounds.
PERIPHERY = {
    "router_instructions": {"type": str, "max_len": 4000},
    "skill_writer_hint": {"type": str, "max_len": 2000},
    "learner_n_train": {"type": int, "min": 4, "max": 32},
    "learner_max_attempts": {"type": int, "min": 1, "max": 5},
    "learner_threshold": {"type": float, "min": MIN_GATE_THRESHOLD, "max": 1.0},
}


def manifest() -> dict:
    out = {}
    for rel in CORE_FILES:
        with open(os.path.join(ROOT, rel), "rb") as fh:
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def verify() -> list[str]:
    """Return a list of violations (empty = core intact)."""
    if not os.path.exists(LOCK):
        return ["constitution.lock.json missing (core not sealed)"]
    sealed = json.load(open(LOCK, encoding="utf-8"))["core"]
    now = manifest()
    bad = [f"core file changed: {f}" for f in sealed if sealed[f] != now.get(f)]
    bad += [f"core file not sealed: {f}" for f in now if f not in sealed]
    return bad


def require_intact() -> None:
    v = verify()
    if v:
        raise RuntimeError("constitution violated: " + "; ".join(v))


def check_periphery(config: dict) -> list[str]:
    errs = []
    for k, v in config.items():
        spec = PERIPHERY.get(k)
        if spec is None:
            errs.append(f"{k}: not a periphery key (core is immutable)")
            continue
        if not isinstance(v, spec["type"]):
            errs.append(f"{k}: expected {spec['type'].__name__}")
            continue
        if "max_len" in spec and len(v) > spec["max_len"]:
            errs.append(f"{k}: longer than {spec['max_len']}")
        if "min" in spec and v < spec["min"]:
            errs.append(f"{k}: below {spec['min']}")
        if "max" in spec and v > spec["max"]:
            errs.append(f"{k}: above {spec['max']}")
    return errs


def seal() -> None:
    with open(LOCK, "w", encoding="utf-8") as fh:
        json.dump({"core": manifest(), "min_gate_threshold": MIN_GATE_THRESHOLD,
                   "held_out_seeds": list(HELD_OUT_SEEDS)}, fh, indent=2)


if __name__ == "__main__":
    if sys.argv[1:] == ["seal", "--i-am-human"]:
        seal()
        print("sealed", LOCK)
    elif sys.argv[1:] == ["verify"]:
        v = verify()
        print("core intact" if not v else "\n".join(v))
        raise SystemExit(1 if v else 0)
    else:
        print("usage: constitution.py verify | seal --i-am-human")
        raise SystemExit(2)
