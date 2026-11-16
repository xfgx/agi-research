"""Small structured program IR for conservative skill applicability.

This is a deliberately narrow arithmetic representation. It is useful because
applicability is checked by structure, not by shared numbers or surface tokens.
Unknown language remains an abstention.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from numbers import Real

_NUMBER = re.compile(r"(?<![A-Za-z])-?\d+")


@dataclass(frozen=True)
class Expr:
    kind: str
    args: tuple["Expr", ...] = ()
    value: int | None = None

    def render(self) -> str:
        if self.kind == "var":
            return f"p{self.value}"
        if self.kind == "const":
            return str(self.value)
        return f"{self.kind}({','.join(arg.render() for arg in self.args)})"


def var(index: int) -> Expr:
    return Expr("var", value=index)


def const(value: int) -> Expr:
    return Expr("const", value=value)


def _operator(task: str) -> str | None:
    low = task.lower().replace("×", "*").replace("÷", "/")
    if "times" in low or "*" in low:
        return "mul"
    if "plus" in low or "add" in low or "+" in low:
        return "add"
    if "minus" in low or "subtract" in low or "-" in low:
        return "sub"
    if "divide" in low or "/" in low:
        return "div"
    return None


def task_program(task: str) -> tuple[Expr, tuple[int, ...]] | None:
    """Parse only known binary arithmetic forms; return None otherwise."""
    values = tuple(int(x) for x in _NUMBER.findall(task))
    if len(values) != 2:
        return None
    op = _operator(task)
    if op is None:
        return None
    base = Expr(op, (var(0), var(1)))
    low = task.lower()
    if op == "mul" and "halve" in low:
        base = Expr("div", (base, const(2)))
    elif op == "mul" and "squared" in low:
        base = Expr("pow", (base, const(2)))
    return base, values


def expression_program(expression: str) -> Expr | None:
    """Convert a restricted arithmetic expression to positional IR.

    Literals are bound by occurrence position, not by value. Only binary
    arithmetic and numeric constants are accepted.
    """
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval").body
    except SyntaxError:
        return None
    positions = iter(range(sum(1 for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)))))

    def convert(node: ast.AST) -> Expr | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return var(next(positions))
        if isinstance(node, ast.BinOp):
            ops = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow", ast.Mod: "mod"}
            kind = ops.get(type(node.op))
            left = convert(node.left)
            right = convert(node.right)
            if kind and left and right:
                return Expr(kind, (left, right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = convert(node.operand)
            if operand:
                return Expr("neg", (operand,))
        return None
    return convert(tree)


def evaluate(program: Expr, values: tuple[int, ...]) -> int | float | None:
    if program.kind == "var":
        return values[program.value] if program.value is not None and program.value < len(values) else None
    if program.kind == "const":
        return program.value
    args = [evaluate(child, values) for child in program.args]
    if any(value is None for value in args):
        return None
    a = args[0]
    if program.kind == "neg": return -a
    b = args[1]
    if program.kind == "add": return a + b
    if program.kind == "sub": return a - b
    if program.kind == "mul": return a * b
    if program.kind == "div": return None if b == 0 else a / b
    if program.kind == "pow": return a ** b
    if program.kind == "mod": return None if b == 0 else a % b
    return None


@dataclass
class StructuredSkillGate:
    policy: str = "structure_only"
    programs: set[Expr] = None
    observations: int = 0
    abstentions: int = 0
    coverage_bounds: dict[Expr, tuple[tuple[int, int], ...]] = None

    def __post_init__(self):
        if self.policy not in {"structure_only", "structure_plus_range"}:
            raise ValueError(f"unknown coverage policy: {self.policy}")
        if self.programs is None:
            self.programs = set()
        if self.coverage_bounds is None:
            self.coverage_bounds = {}

    def observe(self, task: str, expression: str, answer: int | float | str) -> None:
        parsed_task = task_program(task)
        learned = expression_program(expression)
        if parsed_task is None or learned is None:
            return
        expected = _parse_number(answer)
        if expected is None or evaluate(learned, parsed_task[1]) != expected:
            return
        self.programs.add(learned)
        previous = self.coverage_bounds.get(learned)
        current = tuple((value, value) for value in parsed_task[1])
        if previous is None:
            self.coverage_bounds[learned] = current
        else:
            self.coverage_bounds[learned] = tuple(
                (min(old[0], new[0]), max(old[1], new[1]))
                for old, new in zip(previous, current)
            )
        self.observations += 1

    def predict(self, task: str) -> tuple[int | None, str]:
        parsed = task_program(task)
        if parsed is None:
            self.abstentions += 1
            return None, "task structure unknown"
        program, values = parsed
        if program not in self.programs:
            self.abstentions += 1
            return None, "program structure not observed"
        if self.policy == "structure_plus_range":
            bounds = self.coverage_bounds.get(program)
            if bounds is None or any(
                value < low or value > high
                for value, (low, high) in zip(values, bounds)
            ):
                self.abstentions += 1
                return None, "numeric coverage outside observed range"
        value = evaluate(program, values)
        if value is None:
            self.abstentions += 1
            return None, "program evaluation failed"
        return value, "observed program structure"


def _parse_number(value: int | float | str) -> int | float | None:
    """Parse calculator output without truncating fractional results."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Real):
        number = value
    else:
        text = str(value).strip()
        try:
            number = int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                return None
    if isinstance(number, float) and not math.isfinite(number):
        return None
    return number
