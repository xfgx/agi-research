# Stage 23 — retention and interference

## Background

Continual adaptation is incomplete if learning a new task destroys an old
skill. A general agent needs both plasticity and stability: it must update a
held-out task hypothesis while retaining previously verified capabilities.

Stage 23 keeps two family-specific hypothesis spaces in memory. `alpha` and
`beta` use the same abstract operation registry but different hidden pipeline
orders. They receive demonstrations sequentially. The memory is keyed by
family, so evidence for `beta` must not overwrite `alpha`.

## Intuition

The important comparison is not only accuracy after learning. We measure the
same alpha holdouts before and after beta learning. If they change, the system
has interference. We also fingerprint the trusted registry so learning cannot
silently mutate executable behavior.

A safe continual learner should satisfy:

- old-family accuracy does not decrease;
- new-family evidence reduces only the new-family hypothesis space;
- false accepts stay at zero;
- trusted operation implementations remain unchanged.

## Verification

```text
python evals/retention_interference.py
python -m compileall -q src evals tests
```

The local run verified:

- alpha: 3/3 correct before beta and 3/3 after beta;
- beta: 3/3 correct after its demonstrations;
- alpha and beta false accepts: zero;
- trusted registry: unchanged;
- alpha survivor set: unchanged by beta learning.

No network or API key is used.

## Limits

This is a bounded symbolic retention test, not evidence of AGI. It does not
measure long-term memory capacity, task interference under resource pressure,
or open-ended skill acquisition. The next extension should add many families,
finite memory budgets, deliberate conflicts, and retention tests over long
sequences of updates.
