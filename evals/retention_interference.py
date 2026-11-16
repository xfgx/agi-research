"""Stage 23: retention and cross-family interference evaluation."""
from __future__ import annotations
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from candidate_schema import TrustedOperation
from retention_memory import FamilyMemory, make_family

OPS = ("sort_sequence", "reverse_sequence", "rotate_sequence")

def registry():
    def parse(value): return [int(part) for part in str(value).split("|")]
    def render(value): return "|".join(str(item) for item in value)
    return {
        "sort_sequence": TrustedOperation("sort_sequence", "sequence", "sequence", lambda value: render(sorted(parse(value)))),
        "reverse_sequence": TrustedOperation("reverse_sequence", "sequence", "sequence", lambda value: render(list(reversed(parse(value))))),
        "rotate_sequence": TrustedOperation("rotate_sequence", "sequence", "sequence", lambda value: render(parse(value)[1:] + [parse(value)[0]])),
    }

def candidate(ops):
    return {"name": "p_" + "_".join(op.removesuffix("_sequence") for op in ops), "input_type": "sequence", "target": list(ops)}

def run():
    reg = registry()
    candidates = tuple(candidate(ops) for ops in itertools.permutations(OPS))
    alpha = make_family("alpha", ("sort_sequence", "reverse_sequence", "rotate_sequence"), reg, candidates)
    beta = make_family("beta", ("reverse_sequence", "sort_sequence", "rotate_sequence"), reg, candidates)
    memory = FamilyMemory({"alpha": alpha, "beta": beta})
    before_fingerprint = memory.fingerprint()
    alpha_demo = ("3|1|4|2", "8|0|5|2")
    beta_demo = ("9|2|6|1", "7|0|4|3")
    for value in alpha_demo: memory.observe("alpha", value, alpha.answer(value))
    alpha_holdouts = ("9|1|4|2", "8|3|7|0", "5|2|6|1")
    alpha_before_beta = [memory.predict("alpha", value) for value in alpha_holdouts]
    alpha_accuracy_before = sum(p.value == alpha.answer(v) for p, v in zip(alpha_before_beta, alpha_holdouts))
    for value in beta_demo: memory.observe("beta", value, beta.answer(value))
    alpha_after_beta = [memory.predict("alpha", value) for value in alpha_holdouts]
    beta_holdouts = ("6|2|8|1", "4|9|0|3", "5|7|1|2")
    beta_after = [memory.predict("beta", value) for value in beta_holdouts]
    return {
        "alpha_survivors_before_beta": len(memory.remaining["alpha"]),
        "beta_survivors_after_learning": len(memory.remaining["beta"]),
        "alpha_accuracy_before_beta": alpha_accuracy_before,
        "alpha_accuracy_after_beta": sum(p.value == alpha.answer(v) for p, v in zip(alpha_after_beta, alpha_holdouts)),
        "beta_accuracy_after_learning": sum(p.value == beta.answer(v) for p, v in zip(beta_after, beta_holdouts)),
        "alpha_false_accepts_after_beta": sum(p.value is not None and p.value != alpha.answer(v) for p, v in zip(alpha_after_beta, alpha_holdouts)),
        "beta_false_accepts_after_learning": sum(p.value is not None and p.value != beta.answer(v) for p, v in zip(beta_after, beta_holdouts)),
        "cross_family_interference": memory.remaining["alpha"] == [],
        "registry_unchanged": before_fingerprint == memory.fingerprint(),
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
