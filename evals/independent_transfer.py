"""Stage 20: schema transfer across independent execution environments."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from independent_envs import CharacterTextEnvironment, TokenTextEnvironment

CANDIDATE = {"name": "transfer_text", "input_type": "text", "target": ["uppercase_text", "reverse_text"]}

def run() -> dict[str, object]:
    first = CharacterTextEnvironment()
    second = TokenTextEnvironment()
    registry_a = first.registry()
    registry_b = second.registry()
    if registry_a is registry_b or registry_a["reverse_text"].run is registry_b["reverse_text"].run:
        raise AssertionError("environments share an operation implementation")
    a = first.evaluate(CANDIDATE, "red blue")
    b = second.evaluate(CANDIDATE, "red blue")
    return {
        "candidate": CANDIDATE,
        "environments": {
            a.environment: {"output": a.value, "validated": True},
            b.environment: {"output": b.value, "validated": True},
        },
        "schema_transfer": a.candidate.target == b.candidate.target,
        "semantic_outputs_differ": a.value != b.value,
        "shared_registry": False,
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
