# Stage 22 — continual learning in a held-out environment

## Background

A pipeline transferred from one environment is a prior, not a fact. If the
second environment changes representation or task semantics, blindly trusting
the old pipeline creates confident errors. Stage 22 tests whether the system
can carry uncertainty forward, acquire new evidence, and adapt without
modifying trusted executable code.

The held-out environment uses a delimited-string representation and hides the
pipeline:

```text
reverse_sequence -> sort_sequence -> rotate_sequence
```

The transferred prior is deliberately different:

```text
sort_sequence -> reverse_sequence -> rotate_sequence
```

## Intuition

The learner starts with a bounded library of six typed permutations. Two
held-out demonstrations filter that library. It predicts only after one
candidate remains. The operation registry is fingerprinted before learning
and checked after learning; continual adaptation may change the declarative
hypothesis, but never the trusted implementation.

This distinguishes three outcomes:

- **wrong transfer:** the old pipeline is rejected by the new evidence;
- **safe uncertainty:** multiple survivors cause abstention;
- **adaptation:** one survivor gives correct held-out predictions.

## Verification

```text
python evals/continual_transfer.py
python -m compileall -q src evals tests
```

The local run checks:

- the transferred pipeline makes a wrong pre-adaptation prediction;
- two demonstrations leave exactly the held-out target;
- all three holdouts are correct after adaptation;
- post-adaptation false accepts are zero;
- the trusted registry fingerprint is unchanged.

No network or API key is used.

## Limits

This is still a bounded symbolic experiment. It demonstrates a measurable
continual-learning invariant, not open-ended learning or AGI. The next step is
to make evidence arrive through a real tool interface and to test retention,
interference, and transfer across many independently generated environments.
