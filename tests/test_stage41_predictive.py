from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from stage41_predictive import run_predictive_baseline


def test_predictive_acceptance_restores_nonzero_verified_coverage():
    result = run_predictive_baseline()
    cases = result["cases"]
    assert cases["in_grammar_discriminable"]["status"] == "verified_accept"
    assert cases["in_grammar_discriminable"]["future_verified_matches"] == 4
    assert cases["out_of_grammar_trap"]["status"] == "verified_accept"
    assert cases["out_of_grammar_trap"]["audit_match"] is False
    assert cases["out_of_test_space_trap"]["status"] == "ambiguous"
    assert cases["zero_budget"]["status"] == "budget_exhausted"
    assert cases["zero_budget"]["future_verified_matches"] == 0
    assert result["future_inputs_contain_99"] is False