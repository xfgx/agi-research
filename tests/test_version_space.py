import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from version_space import VersionSpace  # noqa: E402


def trained() -> VersionSpace:
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    gate.observe("3 * 7", "3*7", 21)
    return gate


def test_same_operator_is_accepted_after_identifying_trace():
    result = trained().predict("17 * 23")
    assert result.value == 391
    assert result.reason == "unanimous scoped hypothesis"


def test_symbolic_new_operator_abstains():
    result = trained().predict("17 + 23")
    assert result.value is None
    assert result.reason == "operator has no surviving hypotheses"


def test_worded_new_operator_abstains():
    result = trained().predict("add 17 and 23")
    assert result.value is None


def test_unknown_operator_abstains_instead_of_assuming_scope():
    result = trained().predict("calculate 17 by 23")
    assert result.value is None
    assert result.reason == "operator not recognized"


def test_aliased_prefix_abstains_before_identifying_trace():
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    result = gate.predict("17 * 23")
    assert result.value is None
    assert result.reason == "surviving hypotheses disagree"


def test_agent_can_opt_into_structured_skill_admission():
    from agent import Agent
    from model_port import MockModel
    from skills import SkillLibrary
    library = SkillLibrary()
    agent = Agent(model=MockModel(), use_critic=True, skills=library,
                  use_structured_skills=True)
    first = agent.run("5 * 5")
    second = agent.run("5 * 5")
    assert first.answer == "25" and first.from_skill is False
    assert second.answer == "25" and second.from_skill is True


def test_structured_library_rejects_composition():
    from skills import SkillLibrary
    library = SkillLibrary()
    library.learn_structured("5 * 5", "5*5", "25")
    assert library.lookup_structured("5 * 5 then halve it") is None


def test_structured_learning_uses_calculator_observation_for_paraphrases():
    from agent import Agent
    from skills import SkillLibrary

    class WordedCalculator:
        def generate(self, instructions, messages):
            if any(
                m["role"] == "user" and m["content"].startswith("OBSERVATION:")
                for m in messages
            ):
                return "FINAL: 44"
            return 'ACTION: calculator {"expression": "4*11"}'

    library = SkillLibrary()
    agent = Agent(
        model=WordedCalculator(),
        use_critic=True,
        skills=library,
        use_structured_skills=True,
    )
    first = agent.run("compute 4 times 11")
    second = agent.run("compute 4 times 11")
    assert first.answer == "44" and first.from_skill is False
    assert second.answer == "44" and second.from_skill is True


def test_structured_learning_rejects_wrong_final_after_calculator():
    from agent import Agent
    from skills import SkillLibrary

    class WrongFinal:
        def generate(self, instructions, messages):
            if any(
                m["role"] == "user" and m["content"].startswith("OBSERVATION:")
                for m in messages
            ):
                return "FINAL: 45"
            return 'ACTION: calculator {"expression": "4*11"}'

    library = SkillLibrary()
    Agent(
        model=WrongFinal(),
        use_critic=False,
        skills=library,
        use_structured_skills=True,
    ).run("compute 4 times 11")
    assert library.lookup_structured("compute 4 times 11") is None
