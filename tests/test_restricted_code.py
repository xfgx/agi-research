import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from restricted_code import RestrictedCodeRunner  # noqa: E402


def test_restricted_runner_handles_bounded_arithmetic():
    result = RestrictedCodeRunner().run("x = 4 * 11\nx + 1")
    assert result.ok is True
    assert result.output == "45"


def test_restricted_runner_rejects_effectful_python_constructs():
    runner = RestrictedCodeRunner()
    for source in ("import os", "__import__('os')", "x.attr", "open('x')"):
        result = runner.run(source)
        assert result.ok is False
        assert result.output.startswith("rejected:")


def test_restricted_runner_has_resource_bounds():
    runner = RestrictedCodeRunner()
    assert runner.run("2 ** 13").ok is False
    assert runner.run("10 ** 12").ok is True
    assert runner.run("10 ** 13").ok is False
    assert runner.run("x", {"x": 10 ** 1000}).ok is False