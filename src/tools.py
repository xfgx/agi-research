"""
Tools / actuators.

Each tool declares whether it is `sensitive` (externally effective / irreversible).
Sensitive tools must pass the Safety layer's approval gate before running
(see safety.py). The calculator and memory tools are non-sensitive.
"""
from __future__ import annotations

import ast
import operator as op
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    run: Callable[[dict], str]
    sensitive: bool = False


_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod,
    ast.USub: op.neg, ast.UAdd: op.pos, ast.FloorDiv: op.floordiv,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def _calculator(args: dict) -> str:
    expr = str(args.get("expression", ""))
    tree = ast.parse(expr, mode="eval")
    value = _eval(tree.body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


calculator = Tool(
    name="calculator",
    description='Evaluate an arithmetic expression. Args: {"expression": "2 + 2*3"}',
    run=_calculator,
    sensitive=False,
)


def _write_note(args: dict) -> str:
    return f"note written: {args.get('text','')!r}"


write_note = Tool(
    name="write_note",
    description='Persist a note. Args: {"text": "..."} (sensitive, approval-gated)',
    run=_write_note,
    sensitive=True,
)


DEFAULT_TOOLS = {t.name: t for t in (calculator, write_note)}


def make_memory_tools(memory):
    """Build remember/recall tools backed by a shared Memory instance.

    `remember` is non-sensitive here (writes to the agent's own scratch memory,
    not an external system). Set sensitive=True if memory is externally visible.
    """
    def _remember(args: dict) -> str:
        key = str(args.get("key", "")).strip()
        value = str(args.get("value", "")).strip()
        if not key:
            return "error: missing key"
        memory.remember(key, value)
        return f"remembered: {key} = {value}"

    def _recall(args: dict) -> str:
        key = str(args.get("key", "")).strip()
        val = memory.recall(key)
        return val if val is not None else "unknown"

    remember = Tool(
        name="remember",
        description='Store a fact. Args: {"key": "...", "value": "..."}',
        run=_remember,
        sensitive=False,
    )
    recall = Tool(
        name="recall",
        description='Retrieve a stored fact. Args: {"key": "..."}',
        run=_recall,
        sensitive=False,
    )
    return {remember.name: remember, recall.name: recall}
