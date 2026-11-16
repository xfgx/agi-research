# Stage 21 — long-horizon transfer across representations

## Background

Stage 20 separated two execution semantics, but both environments still used
strings. A stronger test keeps the declarative type abstract while changing
the concrete representation and increasing the horizon.

Stage 21 uses a three-step pipeline:

```text
sort_sequence -> reverse_sequence -> rotate_sequence
```

The first environment stores a sequence as `list[int]`. The second stores the
same abstract sequence as a pipe-delimited string. Each environment has its
own parser, renderer, and operation callables.

## Intuition

A transferable skill should be more than a memorized output string. The
candidate describes a typed procedure. Each environment validates the
procedure against its own registry and executes it using its own representation
boundary. The result is compared to the local representation, while the
candidate structure is compared separately.

The three-step horizon also prevents a one-operation shortcut from passing.

## Verification

```text
python evals/representation_transfer.py
python -m compileall -q src evals tests
```

Expected results:

- list environment: `[3, 2, 1, 4]`;
- delimited environment: `3|2|1|4`;
- candidate transfer: true;
- independent implementations: true.

No network or API key is used. Direct tests also verify that every operation
callable is distinct across the environments.

## Limits

This remains a bounded synthetic capability gate. It tests typed procedural
transfer across representations and a longer horizon, not natural-language
grounding, open-ended goals, or AGI. The next meaningful extension is
continual learning: acquire a candidate in one environment, carry only the
validated declarative artifact to a held-out environment, and measure whether
new evidence can repair representation-specific mismatches without changing
trusted code.
