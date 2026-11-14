"""Seeded compositional families for transfer, not a fixed single-rule suite."""
from __future__ import annotations
import random
from compositional_space import CompositionalSpec, Primitive, make_spec

def _perm(rng: random.Random, start: int) -> list[int]:
    value = [start + index for index in range(5)]
    rng.shuffle(value)
    return value

def generate_families(seed: int = 2026) -> tuple[CompositionalSpec, ...]:
    rng = random.Random(seed)
    seq = (
        Primitive("identity", "sequence", "sequence", lambda value: list(value)),
        Primitive("reverse", "sequence", "sequence", lambda value: list(reversed(value))),
        Primitive("sort_asc", "sequence", "sequence", lambda value: sorted(value)),
        Primitive("rotate_left", "sequence", "sequence", lambda value: list(value[1:]) + [value[0]]),
    )
    text = (
        Primitive("identity", "text", "text", lambda value: value),
        Primitive("reverse", "text", "text", lambda value: value[::-1]),
        Primitive("uppercase", "text", "text", lambda value: value.upper()),
        Primitive("sort_chars", "text", "text", lambda value: "".join(sorted(value))),
    )
    record = (
        Primitive("identity", "record", "record", lambda value: dict(value)),
        Primitive("swap", "record", "record", lambda value: {"left": value["right"], "right": value["left"]}),
        Primitive("inc_left", "record", "record", lambda value: {"left": value["left"] + 1, "right": value["right"]}),
        Primitive("inc_right", "record", "record", lambda value: {"left": value["left"], "right": value["right"] + 1}),
    )
    return (
        make_spec("composition_sequence", "sequence", seq, ("sort_asc", "reverse"),
                  ([1, 3, 2], [1, 4, 2]),
                  tuple(_perm(rng, start) for start in (10, 20, 30, 40, 50)),
                  ([8, 1, 5, 3, 2], [7, 4, 9, 1, 6], [2, 9, 3, 8, 4])),
        make_spec("composition_text", "text", text, ("uppercase", "reverse"),
                  ("abc", "xyzz"), ("mno", "stressed", "abca", "qwerty"),
                  ("garden", "xyzz", "hello")),
        make_spec("composition_record", "record", record, ("swap", "inc_left"),
                  ({"left": 2, "right": 1}, {"left": 3, "right": 2}),
                  ({"left": 1, "right": 9}, {"left": 4, "right": 2}, {"left": 7, "right": 3}),
                  ({"left": 10, "right": 6}, {"left": 0, "right": 11}, {"left": 5, "right": 12})),
    )
