"""Fail-closed validation for model-proposed declarative task families.

The candidate is data, not a program. An operation id can only select a
trusted primitive already present in the evaluator's registry. Unknown keys,
code-like fields, unbounded structures, and ill-typed pipelines are rejected.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

MAX_BYTES = 8192
MAX_OPERATIONS = 8
MAX_TARGET_DEPTH = 5
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
FORBIDDEN_KEYS = {
    "code", "source", "expression", "python", "javascript", "import",
    "eval", "exec", "shell", "command", "url", "$ref",
}
ALLOWED_TYPES = {"sequence", "text", "record", "integer", "boolean"}


class CandidateError(ValueError):
    """A candidate failed a safety or typing invariant."""


@dataclass(frozen=True)
class TrustedOperation:
    operation_id: str
    input_type: str
    output_type: str
    run: Callable[[Any], Any]


@dataclass(frozen=True)
class ValidatedCandidate:
    name: str
    input_type: str
    target: tuple[str, ...]
    output_type: str
    operations: tuple[str, ...]


def _reject_forbidden(value: Any) -> None:
    if isinstance(value, dict):
        for key in value:
            if key.lower() in FORBIDDEN_KEYS:
                raise CandidateError(f"forbidden field: {key}")
            _reject_forbidden(value[key])
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden(item)


def parse_candidate_json(raw: str, *, max_bytes: int = MAX_BYTES) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise CandidateError("candidate must be JSON text")
    if len(raw.encode("utf-8")) > max_bytes:
        raise CandidateError("candidate exceeds size limit")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CandidateError("candidate is not valid JSON") from exc
    if not isinstance(value, dict):
        raise CandidateError("candidate root must be an object")
    _reject_forbidden(value)
    return value


def validate_candidate(payload: Mapping[str, Any], registry: Mapping[str, TrustedOperation]) -> ValidatedCandidate:
    if not isinstance(payload, Mapping):
        raise CandidateError("candidate must be an object")
    required = {"name", "input_type", "target"}
    if set(payload) != required:
        raise CandidateError("candidate fields must be exactly name, input_type, target")
    name = payload["name"]
    input_type = payload["input_type"]
    target = payload["target"]
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise CandidateError("invalid candidate name")
    if input_type not in ALLOWED_TYPES:
        raise CandidateError("unsupported input type")
    if not isinstance(target, list) or not 1 <= len(target) <= MAX_TARGET_DEPTH:
        raise CandidateError("target depth is outside bounds")
    current_type = input_type
    for operation_id in target:
        if not isinstance(operation_id, str) or operation_id not in registry:
            raise CandidateError("target references an untrusted operation")
        operation = registry[operation_id]
        if operation.input_type != current_type:
            raise CandidateError("target pipeline is not well typed")
        current_type = operation.output_type
    return ValidatedCandidate(
        name=name,
        input_type=input_type,
        target=tuple(target),
        output_type=current_type,
        operations=tuple(sorted(registry)),
    )


def default_registry() -> dict[str, TrustedOperation]:
    return {
        "identity_sequence": TrustedOperation("identity_sequence", "sequence", "sequence", lambda value: list(value)),
        "reverse_sequence": TrustedOperation("reverse_sequence", "sequence", "sequence", lambda value: list(reversed(value))),
        "sort_sequence": TrustedOperation("sort_sequence", "sequence", "sequence", lambda value: sorted(value)),
        "identity_text": TrustedOperation("identity_text", "text", "text", lambda value: value),
        "reverse_text": TrustedOperation("reverse_text", "text", "text", lambda value: value[::-1]),
        "uppercase_text": TrustedOperation("uppercase_text", "text", "text", lambda value: value.upper()),
        "identity_record": TrustedOperation("identity_record", "record", "record", lambda value: dict(value)),
        "swap_record": TrustedOperation("swap_record", "record", "record", lambda value: {"left": value["right"], "right": value["left"]}),
    }
