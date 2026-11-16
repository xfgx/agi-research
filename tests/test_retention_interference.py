from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Reuse the evaluator's deterministic fixture without network.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from retention_interference import run

def test_learning_beta_does_not_erase_alpha():
    result = run()
    assert result["alpha_survivors_before_beta"] == 1
    assert result["beta_survivors_after_learning"] == 1
    assert result["alpha_accuracy_before_beta"] == 3
    assert result["alpha_accuracy_after_beta"] == 3
    assert result["beta_accuracy_after_learning"] == 3

def test_no_interference_or_false_accepts():
    result = run()
    assert result["alpha_false_accepts_after_beta"] == 0
    assert result["beta_false_accepts_after_learning"] == 0
    assert result["cross_family_interference"] is False
    assert result["registry_unchanged"] is True
