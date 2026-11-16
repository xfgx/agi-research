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


ArgValidator = Callable[[dict], None]
OutputVerifier = Callable[[str], bool]


@dataclass
class Tool:
    name: str
    description: str
    run: Callable[[dict], str]
    sensitive: bool = False
    validate_args: ArgValidator | None = None
    verify_output: OutputVerifier | None = None
    # Optional declarative capability metadata.  The model cannot set these
    # fields; they are supplied by the registered runtime tool.
    operation_id: str | None = None
    input_type: str | None = None
    output_type: str | None = None
    semantic_tags: tuple[str, ...] = ()
    # Only stateless or explicitly thread-safe tools may run in parallel.
    # The executor serializes tools that leave this false.
    parallel_safe: bool = False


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


def _is_ref(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"$ref"}
        and isinstance(value["$ref"], str)
        and bool(value["$ref"].strip())
    )


def _exact_string_args(args: dict, expected: dict[str, int]) -> None:
    """Reject shape/type surprises; allow refs until executor resolution."""
    if not isinstance(args, dict) or set(args) != set(expected):
        raise ValueError(f"arguments must contain exactly: {sorted(expected)}")
    for key, max_length in expected.items():
        value = args[key]
        if _is_ref(value):
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        if len(value) > max_length:
            raise ValueError(f"{key} exceeds max length {max_length}")


def _validate_calculator(args: dict) -> None:
    _exact_string_args(args, {"expression": 256})


def _validate_note(args: dict) -> None:
    _exact_string_args(args, {"text": 2000})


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
    validate_args=_validate_calculator,
    verify_output=lambda output: bool(output.strip()),
)


def _write_note(args: dict) -> str:
    return f"note written: {args.get('text','')!r}"


write_note = Tool(
    name="write_note",
    description='Persist a note. Args: {"text": "..."} (sensitive, approval-gated)',
    run=_write_note,
    sensitive=True,
    validate_args=_validate_note,
    verify_output=lambda output: output.startswith("note written:"),
)


def _validate_assert_equal(args: dict) -> None:
    _exact_string_args(args, {"left": 512, "right": 512})


def _assert_equal(args: dict) -> str:
    return "assertion passed" if args["left"] == args["right"] else "assertion failed"


assert_equal = Tool(
    name="assert_equal",
    description='Verify two text values are equal. Args: {"left": "...", "right": "..."}',
    run=_assert_equal,
    sensitive=False,
    validate_args=_validate_assert_equal,
    verify_output=lambda output: output == "assertion passed",
    parallel_safe=True,
)


def _validate_text(args: dict) -> None:
    _exact_string_args(args, {"text": 2000})


def _validate_two_texts(args: dict) -> None:
    _exact_string_args(args, {"left": 2000, "right": 2000})


def _text_echo(args: dict) -> str:
    return args["text"]


def _text_upper(args: dict) -> str:
    return args["text"].upper()


def _text_lower(args: dict) -> str:
    return args["text"].lower()


def _text_length(args: dict) -> str:
    return str(len(args["text"]))


def _text_concat(args: dict) -> str:
    return args["left"] + args["right"]


echo_text = Tool(
    "echo_text",
    'Return text unchanged. Args: {"text":"..."}',
    _text_echo,
    validate_args=_validate_text,
    verify_output=lambda output: isinstance(output, str),
    parallel_safe=True,
)
uppercase_text = Tool(
    "uppercase_text",
    'Convert text to uppercase. Args: {"text":"..."}',
    _text_upper,
    validate_args=_validate_text,
    verify_output=lambda output: isinstance(output, str),
    parallel_safe=True,
)
lowercase_text = Tool(
    "lowercase_text",
    'Convert text to lowercase. Args: {"text":"..."}',
    _text_lower,
    validate_args=_validate_text,
    verify_output=lambda output: isinstance(output, str),
    parallel_safe=True,
)
text_length = Tool(
    "text_length",
    'Count text characters. Args: {"text":"..."}',
    _text_length,
    validate_args=_validate_text,
    verify_output=lambda output: bool(output.isdigit()),
    parallel_safe=True,
)
concat_text = Tool(
    "concat_text",
    'Concatenate two strings. Args: {"left":"...","right":"..."}',
    _text_concat,
    validate_args=_validate_two_texts,
    verify_output=lambda output: isinstance(output, str),
    parallel_safe=True,
)


DEFAULT_TOOLS = {
    t.name: t
    for t in (
        calculator,
        write_note,
        assert_equal,
        echo_text,
        uppercase_text,
        lowercase_text,
        text_length,
        concat_text,
    )
}


def make_memory_tools(memory):
    """Build remember/recall tools backed by a shared Memory instance.

    `remember` is non-sensitive here (writes to the agent's own scratch memory,
    not an external system). Set sensitive=True if memory is externally visible.
    """
    def _remember(args: dict) -> str:
        _exact_string_args(args, {"key": 128, "value": 512})
        key = args["key"].strip()
        value = args["value"].strip()
        if not key:
            return "error: missing key"
        memory.remember(key, value)
        return f"remembered: {key} = {value}"

    def _recall(args: dict) -> str:
        _exact_string_args(args, {"key": 128})
        key = args["key"].strip()
        val = memory.recall(key)
        return val if val is not None else "unknown"

    remember = Tool(
        name="remember",
        description='Store a fact. Args: {"key": "...", "value": "..."}',
        run=_remember,
        sensitive=False,
        validate_args=lambda args: _exact_string_args(args, {"key": 128, "value": 512}),
        verify_output=lambda output: output.startswith("remembered:"),
    )
    recall = Tool(
        name="recall",
        description='Retrieve a stored fact. Args: {"key": "..."}',
        run=_recall,
        sensitive=False,
        validate_args=lambda args: _exact_string_args(args, {"key": 128}),
        verify_output=lambda output: output != "unknown",
    )
    return {remember.name: remember, recall.name: recall}
