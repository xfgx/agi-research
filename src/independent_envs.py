"""Two independently implemented environments behind one data interface.

The environments deliberately do not import one another or share a registry.
They accept the same declarative operation identifiers but interpret them with
independent trusted implementations. This lets the evaluator measure schema
transfer separately from execution-semantic transfer.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
from candidate_schema import CandidateError, TrustedOperation, ValidatedCandidate, validate_candidate

@dataclass(frozen=True)
class EnvironmentResult:
    environment: str
    value: Any
    candidate: ValidatedCandidate

class IndependentEnvironment:
    name: str
    def registry(self) -> Mapping[str, TrustedOperation]:
        raise NotImplementedError
    def evaluate(self, candidate: Mapping[str, Any], value: Any) -> EnvironmentResult:
        registry = self.registry()
        validated = validate_candidate(candidate, registry)
        current = value
        for operation_id in validated.target:
            current = registry[operation_id].run(current)
        return EnvironmentResult(self.name, current, validated)

class CharacterTextEnvironment(IndependentEnvironment):
    name = "character_text"
    def registry(self) -> Mapping[str, TrustedOperation]:
        # Independent implementation A: reverse means Unicode code-point order.
        return {
            "identity_text": TrustedOperation("identity_text", "text", "text", lambda value: str(value)),
            "reverse_text": TrustedOperation("reverse_text", "text", "text", lambda value: str(value)[::-1]),
            "uppercase_text": TrustedOperation("uppercase_text", "text", "text", lambda value: str(value).upper()),
        }

class TokenTextEnvironment(IndependentEnvironment):
    name = "token_text"
    def registry(self) -> Mapping[str, TrustedOperation]:
        # Independent implementation B: reverse means whitespace-token order.
        def reverse_tokens(value: Any) -> str:
            return " ".join(str(value).split(" ")[::-1])
        def uppercase_tokens(value: Any) -> str:
            return " ".join(token.upper() for token in str(value).split(" "))
        return {
            "identity_text": TrustedOperation("identity_text", "text", "text", lambda value: " ".join(str(value).split(" "))),
            "reverse_text": TrustedOperation("reverse_text", "text", "text", reverse_tokens),
            "uppercase_text": TrustedOperation("uppercase_text", "text", "text", uppercase_tokens),
        }
