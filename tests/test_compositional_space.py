from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compositional_space import CompositionalSpace, Primitive, make_spec
from open_world_families import generate_families

def test_programs_are_well_typed_and_compositional():
    family = generate_families(2026)[0]
    space = CompositionalSpace(family, max_depth=3)
    assert any(program.ops == family.target.ops for program in space._all)
    assert all(program.input_type == family.input_type for program in space._all)

def test_active_probe_is_revalidated_and_reduces_space():
    family = generate_families(2026)[1]
    space = CompositionalSpace(family, max_depth=3)
    for value in family.initial:
        space.observe(value, family.answer(value))
    before = space.candidate_count
    probe = space.select_probe()
    assert probe is not None
    assert space.apply_probe(probe, family.answer(probe.value))
    assert space.candidate_count < before
    assert not space.apply_probe(probe, family.answer(probe.value))

def test_unknown_types_cannot_be_smuggled_into_target():
    primitive = Primitive("identity", "text", "text", lambda value: value)
    try:
        make_spec("bad", "text", (primitive,), ("missing",), ("x",), (), ())
    except ValueError:
        pass
    else:
        raise AssertionError("unknown primitive accepted")
