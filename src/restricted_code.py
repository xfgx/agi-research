"""Restricted, side-effect-free expression tool.

This is deliberately not an arbitrary Python sandbox. It interprets a tiny
AST subset in-process and rejects imports, calls, attributes, loops, file I/O,
and oversized computations. It is suitable for deterministic arithmetic
experiments, not for running untrusted general-purpose code.
"""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from typing import Any, Mapping


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


@dataclass(frozen=True)
class CodeResult:
    ok: bool
    output: str


class RestrictedCodeRunner:
    def __init__(self, *, max_source_chars: int = 2048, max_nodes: int = 64,
                 max_abs_value: float = 1_000_000_000_000) -> None:
        self.max_source_chars = max_source_chars
        self.max_nodes = max_nodes
        self.max_abs_value = max_abs_value

    def run(self, source: str, inputs: Mapping[str, int | float] | None = None) -> CodeResult:
        if not isinstance(source, str) or len(source) > self.max_source_chars:
            return CodeResult(False, "rejected: source too large or not text")
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError:
            return CodeResult(False, "rejected: invalid syntax")
        if sum(1 for _ in ast.walk(tree)) > self.max_nodes:
            return CodeResult(False, "rejected: AST too large")

        env: dict[str, int | float] = {}
        for name, value in (inputs or {}).items():
            if not isinstance(name, str) or not name.isidentifier():
                return CodeResult(False, "rejected: invalid input name")
            if not self._number_ok(value):
                return CodeResult(False, "rejected: invalid input value")
            env[name] = value

        last: int | float | None = None
        try:
            for statement in tree.body:
                if isinstance(statement, ast.Assign):
                    if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                        raise ValueError("only simple assignments are allowed")
                    name = statement.targets[0].id
                    if name.startswith("__"):
                        raise ValueError("dunder names are not allowed")
                    value = self._eval(statement.value, env)
                    env[name] = value
                    last = value
                elif isinstance(statement, ast.Expr):
                    last = self._eval(statement.value, env)
                else:
                    raise ValueError("statement is not allowed")
        except (ArithmeticError, TypeError, ValueError, KeyError) as exc:
            return CodeResult(False, f"rejected: {exc}")
        return CodeResult(True, self._format(last))

    def _eval(self, node: ast.AST, env: Mapping[str, int | float]) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            value = node.value
        elif isinstance(node, ast.Name) and node.id in env:
            value = env[node.id]
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left = self._eval(node.left, env)
            right = self._eval(node.right, env)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent is too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            value = _BINOPS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            value = _UNARYOPS[type(node.op)](self._eval(node.operand, env))
        else:
            raise ValueError("expression node is not allowed")
        if not self._number_ok(value):
            raise ValueError("numeric result exceeds resource bound")
        return value

    def _number_ok(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if isinstance(value, int):
            return abs(value) <= self.max_abs_value
        return math.isfinite(value) and abs(value) <= self.max_abs_value

    @staticmethod
    def _format(value: int | float | None) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)


restricted_code = RestrictedCodeRunner()