from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deliberation import FixedBudgetDeliberator
from episodic_trace import EpisodicStore
from memory import Memory
from tools import calculator


class Model:
    def generate(self, instructions, messages):
        assert "SEARCH_BUDGET=2" in instructions
        return '{"goal":"compute 2 + 3","steps":[{"step_id":"s","action":"calculate","tool":"calculator","args":{"expression":"2 + 3"},"depends_on":[]}]}'


def test_fixed_baseline_uses_one_call_at_fixed_budget():
    result = FixedBudgetDeliberator(Model(), {"calculator": calculator}, budget=2, episodes=EpisodicStore(), semantic=Memory()).run("compute 2 + 3", "fixed")
    assert result.accepted
    assert result.attempts == 1
    assert result.budgets == (2,)
