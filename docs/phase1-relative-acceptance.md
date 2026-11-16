# Phase 1: relative freeze/reveal acceptance

## Background

The forward-model experiment compares predictions with observations emitted by
the world. That is enough to measure a model, but not enough to define a safe
promotion boundary: a candidate must be committed before the future
observations exist.

`RelativeAcceptanceSession` provides that boundary:

```text
freeze(candidate, alternative, future inputs)
reveal(future observations)
score relative performance once
close permanently
```

There is no exact-match oracle. Acceptance means that the candidate has lower
log-loss than the alternative and does not exceed its calibration error beyond
a declared tolerance.

## Intuition

The world supplies observations after the commitment. The agent cannot choose
another future batch after seeing them, and it cannot submit a new model under
the same commitment. This makes the result a relative predictive comparison
rather than an assertion that a model is true.

The session records `freeze` before `reveal`, hashes the model version and
public future-input fingerprints, checks disjointness from training inputs,
and closes after the single score. Malformed order, overlap, duplicate
inputs, or post-reveal reselection is rejected.

## Code

- `src/relative_acceptance.py`
  - input/output batch separation;
  - commitment hash;
  - relative log-loss and calibration scoring;
  - one-way state transition.
- `evals/phase1_acceptance.py`
  - two held-out batches from independent world seeds.
- `tests/test_relative_acceptance.py`
  - normal promotion and anti-leak negative tests.

The output batches are kept by the evaluator and passed only to `reveal`.
The candidate model receives no hidden state and no expected observation.

## Verification

```bash
PYTHONPATH=src:evals python tests/test_relative_acceptance.py
PYTHONPATH=src:evals python evals/phase1_acceptance.py
```

The normal run uses two held-out batches, each with an 8-step public warmup
and a 24-step future horizon. A passing result requires strict relative
log-loss improvement and non-degraded calibration.

## Limitations

The promotion alternative is now the stronger action-only model, not
persistence. The current history model is correctly rejected by this gate.
Persistence remains a diagnostic baseline only. Relative superiority is not
world truth, and a bad alternative can make a weak candidate look good. The
protocol must still be repeated across additional world mechanics and seeds.