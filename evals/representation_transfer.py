"""Stage 21: long-horizon transfer across concrete representations."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from representation_envs import DelimitedSequenceEnvironment, ListSequenceEnvironment

CANDIDATE = {"name": "long_sequence_pipeline", "input_type": "sequence", "target": ["sort_sequence", "reverse_sequence", "rotate_sequence"]}

def run() -> dict[str, object]:
    list_env = ListSequenceEnvironment()
    text_env = DelimitedSequenceEnvironment()
    list_result = list_env.evaluate(CANDIDATE, [3, 1, 2, 4])
    text_result = text_env.evaluate(CANDIDATE, "3|1|2|4")
    a = list_env.registry(); b = text_env.registry()
    independent = all(a[name].run is not b[name].run for name in CANDIDATE["target"])
    return {
        "horizon": len(CANDIDATE["target"]),
        "abstract_type": CANDIDATE["input_type"],
        "transfer": list_result.candidate.target == text_result.candidate.target,
        "independent_implementations": independent,
        "outputs": {list_result.environment: list_result.value, text_result.environment: text_result.value},
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
