"""Bounded answer/ask/abstain policy over a VersionSpace.

The policy turns epistemic uncertainty into one of three explicit actions:

* ``answer`` when the scoped hypotheses agree;
* ``ask_probe`` when a safe discriminating probe exists;
* ``abstain`` when the task is out of scope or the hypotheses are
  observationally equivalent.

The agent never accepts a model-supplied question merely because it is
plausible.  The question must be the probe selected by the local policy from
the current hypothesis space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from active_evidence import Probe, select_probe
from version_space import Prediction, VersionSpace, detect_operator


@dataclass(frozen=True)
class Decision:
    kind: str
    value: int | None
    reason: str
    probe: Probe | None = None


@dataclass
class QuestionPolicy:
    gate: VersionSpace
    probe_domain: range = range(-5, 6)
    probe_answer: Callable[[Probe], int] | None = None

    def decide(self, task: str) -> Decision:
        prediction: Prediction = self.gate.predict(task)
        if prediction.value is not None:
            return Decision("answer", prediction.value, prediction.reason)

        operator = detect_operator(task)
        if operator is None:
            return Decision("abstain", None, prediction.reason)

        probe = select_probe(
            self.gate, operator, operand_domain=self.probe_domain
        )
        if probe is None:
            return Decision(
                "abstain",
                None,
                "no observable probe can reduce current uncertainty",
            )
        return Decision("ask_probe", None, "discriminating probe available", probe)

    def apply_verified_probe(self, probe: Probe, answer: int) -> bool:
        """Apply only the currently selected probe through normal observation."""
        current = select_probe(
            self.gate, probe.operator, operand_domain=self.probe_domain
        )
        if current != probe:
            return False
        self.gate.observe(probe.task, probe.task.replace(" ", ""), answer)
        return True

    def run_with_local_probe(self, task: str) -> Decision:
        """Run a bounded local probe callback, if one was explicitly supplied."""
        decision = self.decide(task)
        if decision.kind != "ask_probe" or self.probe_answer is None:
            return decision
        answer = self.probe_answer(decision.probe)
        if not self.apply_verified_probe(decision.probe, answer):
            return Decision("abstain", None, "probe identity changed")
        return self.decide(task)