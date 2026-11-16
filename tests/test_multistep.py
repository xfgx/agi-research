import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multistep import run  # noqa: E402


def test_held_out_multistep_benchmark_is_fail_closed():
    result = run()
    assert result == {"cases": 3, "accepted": 2, "refused": 1}