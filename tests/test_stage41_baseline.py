from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from stage41_baseline import run_baseline


def test_stage41_layer_zero_baseline_is_frozen():
    result = run_baseline()
    cases = result["cases"]

    assert cases["in_grammar_discriminable"]["status"] == "solved"
    assert cases["in_grammar_discriminable"]["hypothesis"] == (
        "map_sub(pairwise(input))"
    )

    # This is the hole: the runtime accepts the only in-grammar explanation,
    # while the hidden world disagrees on an input outside the experiment pool.
    assert cases["out_of_grammar_trap"]["status"] == "solved"
    assert cases["out_of_grammar_trap"]["audit"]["prediction_matches_hidden_world"] is False

    assert cases["out_of_test_space_trap"]["status"] == "ambiguous"
    assert cases["out_of_test_space_trap"]["hypothesis"] is None
    assert cases["zero_budget"]["status"] == "budget_exhausted"
    assert cases["zero_budget"]["hypothesis"] is None
    assert cases["zero_budget"]["requested_tests"] == 0
    assert cases["zero_budget"]["executed_tests"] == 0