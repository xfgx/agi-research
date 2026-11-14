# Passive replay versus active evidence

## Background

The active question policy is useful only if it improves learning under a
fixed evidence budget. Otherwise it is just an additional control path.

This benchmark compares two arms with identical initial evidence:

- **passive:** spends its third evidence unit on another equal-operand example;
- **active:** spends its third evidence unit on the locally selected
  discriminating probe.

Both arms are scored on the same sealed hold-out tasks.

## Hypothesis

When initial examples are aliased, active evidence should resolve the
ambiguity with the same number of evidence units that passive replay spends
without gaining information.

This is deliberately narrower than an AGI claim. It tests one proposed
cognitive primitive: choosing information-bearing observations instead of
merely consuming more observations.

## Results

The deterministic mechanism test uses 100 repetitions, 3 evidence units per
arm, 12 multiplication holdouts and one unseen addition holdout per
repetition:

- passive: 0/1300 correct, 1300 abstentions, 0 false accepts;
- active: 1200/1300 correct, 100 abstentions on the unseen operator, 0 false
  accepts;
- both arms spend exactly 3 evidence units per repetition.

The active arm intentionally does not answer the addition holdout: that is a
scope refusal and is counted as correct policy behavior, not as a capability
failure.

## Code

`evals/passive_active.py` keeps the hidden task generator and scoring logic in
one place. The active arm uses `QuestionPolicy` and applies the selected probe
through the same `VersionSpace.observe` path as ordinary evidence. No arm can
directly edit the hypothesis set.

## Verification

Run:

```text
PYTHONPATH=src:evals python evals/passive_active.py
PYTHONPATH=src:evals python -m pytest tests/test_passive_active.py
```

The essential invariants are equal evidence budgets, zero false accepts in
both arms, and active improvement only on the in-scope ambiguous family.

## Limitations and next experiment

This benchmark uses an exact arithmetic teacher and a deliberately aliased
training distribution. It proves the mechanism, not broad transfer. The next
test must replace the hand-designed teacher with sealed, diverse API-generated
task families and compare active and passive arms at equal model-call and
monetary budgets.