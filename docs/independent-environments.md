# Stage 20 — transfer across independent environments

## Background

A learner can appear to transfer while secretly depending on the same oracle
that generated and scored its tasks. Stage 20 separates two claims:

1. a declarative candidate schema can be validated in more than one
   environment; and
2. execution semantics are not accidentally shared between those environments.

The environments expose the same operation identifiers (`uppercase_text` and
`reverse_text`) but implement them independently. In the character environment
reverse means Unicode code-point order. In the token environment reverse means
whitespace-token order. The schema transfers; the resulting values differ in a
predictable, locally verified way.

> **Callout:** different outputs are intentional. Transfer here means that the
> typed procedure is accepted and executed by a second environment, not that
two environments with different semantics must produce identical strings.

## Intuition

If both environments imported one registry, a passing result would mostly show
that the evaluator reused its own code. Instead each environment constructs a
fresh registry and supplies it to the same fail-closed candidate validator.
The evaluator checks both that the schema survives and that the operation
implementations are not the same callable.

## Code

- `src/independent_envs.py` defines the common environment protocol plus two
  separate implementations.
- `evals/independent_transfer.py` applies one typed composition in both
  environments and reports schema transfer separately from semantic output.
- The negative test verifies that a candidate referencing an absent operation
  is rejected rather than silently approximated.

No model-generated code is executed. Only trusted local callables behind the
operation identifiers can run.

## Verification

```text
python evals/independent_transfer.py
python -m compileall -q src evals tests
```

Expected local result for input `red blue`:

- character environment: `EULB DER`;
- token environment: `BLUE RED`;
- schema transfer: true;
- shared registry: false.

The test also rejects an operation missing from the second environment.

## Limits and next gate

This is still a small text experiment. It demonstrates how to measure
cross-environment transfer without a shared operation implementation; it does
not establish broad intelligence. The next gate should add independently
implemented environments with different input representations and a longer
horizon, then measure whether a learned candidate remains useful under a
strictly held-out environment.
