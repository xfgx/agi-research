"""Typed compositional program space for open-ended transfer experiments."""
from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable

def key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

@dataclass(frozen=True)
class Primitive:
    name: str
    input_type: str
    output_type: str
    run: Callable[[Any], Any]

@dataclass(frozen=True)
class Program:
    ops: tuple[str, ...]
    input_type: str
    output_type: str
    def render(self) -> str:
        return " -> ".join(self.ops)
    def apply(self, registry: dict[str, Primitive], value: Any) -> Any:
        current = value
        for name in self.ops:
            current = registry[name].run(current)
        return current

@dataclass(frozen=True)
class CompositionalSpec:
    name: str
    input_type: str
    primitives: tuple[Primitive, ...]
    target: Program
    initial: tuple[Any, ...]
    probes: tuple[Any, ...]
    holdouts: tuple[Any, ...]
    @property
    def registry(self) -> dict[str, Primitive]:
        return {p.name: p for p in self.primitives}
    def answer(self, value: Any) -> Any:
        return self.target.apply(self.registry, value)

@dataclass(frozen=True)
class Prediction:
    value: Any | None
    reason: str
    programs: tuple[str, ...] = ()

@dataclass(frozen=True)
class Probe:
    value: Any
    partitions: tuple[tuple[str, tuple[str, ...]], ...]
    expected_remaining: float

class CompositionalSpace:
    """Version space over well-typed programs with active probes."""
    def __init__(self, spec: CompositionalSpec, max_depth: int = 3) -> None:
        if not 1 <= max_depth <= 5:
            raise ValueError("max_depth must be between 1 and 5")
        self.spec = spec
        self.max_depth = max_depth
        self._all = self._enumerate()
        self.remaining: set[Program] = set(self._all)
        self.observations = 0

    def _enumerate(self) -> tuple[Program, ...]:
        by_input: dict[str, list[Primitive]] = {}
        for primitive in self.spec.primitives:
            by_input.setdefault(primitive.input_type, []).append(primitive)
        programs: set[Program] = set()
        def extend(ops: tuple[str, ...], current_type: str, output_type: str) -> None:
            if ops:
                programs.add(Program(ops, self.spec.input_type, output_type))
            if len(ops) >= self.max_depth:
                return
            for primitive in by_input.get(current_type, ()):
                extend(ops + (primitive.name,), primitive.output_type, primitive.output_type)
        extend((), self.spec.input_type, self.spec.input_type)
        return tuple(sorted(programs, key=lambda p: (len(p.ops), p.ops)))

    @property
    def candidate_count(self) -> int:
        return len(self.remaining)

    def observe(self, value: Any, answer: Any) -> None:
        expected = key(answer)
        registry = self.spec.registry
        self.remaining = {p for p in self.remaining if key(p.apply(registry, value)) == expected}
        self.observations += 1

    def predict(self, value: Any) -> Prediction:
        if not self.remaining:
            return Prediction(None, "no surviving typed programs")
        registry = self.spec.registry
        outputs: dict[str, Any] = {}
        for program in self.remaining:
            result = program.apply(registry, value)
            outputs.setdefault(key(result), result)
        names = tuple(sorted(p.render() for p in self.remaining))
        if len(outputs) != 1:
            return Prediction(None, "surviving programs disagree", names)
        return Prediction(next(iter(outputs.values())), "unanimous typed program", names)

    def select_probe(self) -> Probe | None:
        if len(self.remaining) < 2:
            return None
        registry = self.spec.registry
        candidates: list[Probe] = []
        for value in self.spec.probes:
            groups: dict[str, list[str]] = {}
            for program in self.remaining:
                groups.setdefault(key(program.apply(registry, value)), []).append(program.render())
            if len(groups) < 2:
                continue
            total = len(self.remaining)
            expected = sum(len(group) ** 2 for group in groups.values()) / total
            candidates.append(Probe(value, tuple((out, tuple(sorted(names))) for out, names in sorted(groups.items())), expected))
        if not candidates:
            return None
        return min(candidates, key=lambda p: (p.expected_remaining, key(p.value)))

    def apply_probe(self, probe: Probe, answer: Any) -> bool:
        if self.select_probe() != probe:
            return False
        self.observe(probe.value, answer)
        return True

def make_spec(name: str, input_type: str, primitives: Iterable[Primitive], target_ops: tuple[str, ...], initial: tuple[Any, ...], probes: tuple[Any, ...], holdouts: tuple[Any, ...]) -> CompositionalSpec:
    primitive_tuple = tuple(primitives)
    registry = {p.name: p for p in primitive_tuple}
    if not target_ops:
        raise ValueError("target must contain at least one operation")
    current = input_type
    for op in target_ops:
        primitive = registry.get(op)
        if primitive is None or primitive.input_type != current:
            raise ValueError("target is not well typed")
        current = primitive.output_type
    return CompositionalSpec(name, input_type, primitive_tuple, Program(target_ops, input_type, current), initial, probes, holdouts)
