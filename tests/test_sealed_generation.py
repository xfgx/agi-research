import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sealed_generation import generate_families  # noqa: E402
from quota import QuotaController, QuotaWindow  # noqa: E402


def test_generated_families_are_typed_and_reproducible():
    first = generate_families(7)
    second = generate_families(7)
    assert [family.name for family in first] == [family.name for family in second]
    assert [family.initial for family in first] == [family.initial for family in second]
    for family in first:
        assert family.tool_schema()["parameters"]["required"] == ["operation", "value"]
        assert family.output(family.initial[0]) is not None


def test_quota_controller_rotates_explicit_windows():
    controller = QuotaController((
        QuotaWindow("w1", max_calls=1, max_cost=1.0),
        QuotaWindow("w2", max_calls=1, max_cost=1.0),
    ))
    first = controller.acquire(0.2)
    second = controller.acquire(0.2)
    third = controller.acquire(0.2)
    assert first is not None and second is not None and third is None
    controller.record_cost(first, 0.2)
    assert controller.report()[0]["calls"] == 1