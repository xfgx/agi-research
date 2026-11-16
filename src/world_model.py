"""A conservative exact-match outcome model.

This is the first measurable world-model slice: it records verified
action/outcome pairs and predicts only for an exact normalized action
signature. Unknown actions return an abstention instead of hallucinating a
consequence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping


def _signature(action: str, args: Mapping[str, Any]) -> str:
    return action.strip().lower() + "|" + json.dumps(
        dict(args), sort_keys=True, separators=(",", ":"), default=str
    )


@dataclass(frozen=True)
class Prediction:
    output: str | None
    reason: str


@dataclass
class ExactOutcomeModel:
    observations: dict[str, str] = field(default_factory=dict)

    def observe(
        self,
        action: str,
        args: Mapping[str, Any],
        output: str,
        *,
        verified: bool,
    ) -> None:
        if not verified:
            return
        key = _signature(action, args)
        previous = self.observations.get(key)
        if previous is not None and previous != output:
            # Conflicting evidence invalidates the prediction rather than
            # silently replacing the old outcome.
            self.observations.pop(key, None)
            return
        self.observations[key] = output

    def predict(self, action: str, args: Mapping[str, Any]) -> Prediction:
        output = self.observations.get(_signature(action, args))
        if output is None:
            return Prediction(None, "unknown action outcome")
        return Prediction(output, "verified exact-match outcome")