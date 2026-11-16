from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deliberation import AdaptiveDeliberator
from episodic_trace import EpisodicStore
from memory import Memory
from tools import calculator


class BudgetSensitiveModel:
    def __init__(self):
        self.calls = []

    def generate(self, instructions, messages):
        self.calls.append(instructions.splitlines()[0])
        if "SEARCH_BUDGET=1" in instructions:
            return '{"goal":"compute 2 + 3","steps":[{"step_id":"s","action":"calculate","tool":"calculator","args":{"expression":"2 + 3","extra":"reject"},"depends_on":[]}]}'
        return '{"goal":"compute 2 + 3","steps":[{"step_id":"s","action":"calculate","tool":"calculator","args":{"expression":"2 + 3"},"depends_on":[]}]}'


def test_budget_grows_only_after_rejected_proposal():
    model = BudgetSensitiveModel()
    result = AdaptiveDeliberator(model, {"calculator": calculator}, episodes=EpisodicStore(), semantic=Memory(), max_attempts=3).run("compute 2 + 3", "e")
    assert result.accepted
    assert result.attempts == 2
    assert result.budgets == (1, 2)
    assert len(model.calls) == 2


def test_failed_attempts_are_not_semantic_memory():
    model = BudgetSensitiveModel()
    episodes, semantic = EpisodicStore(), Memory()
    result = AdaptiveDeliberator(model, {"calculator": calculator}, episodes=episodes, semantic=semantic, max_attempts=1).run("compute 2 + 3", "e")
    assert not result.accepted
    assert semantic.recall("verified:compute 2 + 3") is None
    assert len(episodes.search("compute", verified_only=True)) == 0
