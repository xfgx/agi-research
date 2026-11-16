# Live multi-family replay

## Scope

This is the first controlled attempt to remove arithmetic-only dependence.
Three typed families use native function calls:

- list ordering;
- string transformation;
- numeric summary.

Each family has a small trusted local reference rule set. The API model
supplies only a native operation/value trace. The local verifier checks the
operation and input shape before the result teaches the family VersionSpace.

## Equal-budget protocol

For each family and repetition:

1. two aliased examples are sent through the API and shared by both arms;
2. passive spends one branch call on another aliased example;
3. active spends one branch call on the selected discriminating probe;
4. both arms are scored on the same sealed holdout values.

Unavailable HTTP responses are not counted as refusals or capability failures.
Raw responses and credentials are not persisted.

## Reproduction

```text
ADAPTION_API_KEY="$(cat /path/to/key)" \
LIVE_MULTI_REPS=3 \
PYTHONPATH=src:evals \
python evals/live_multifamily.py
```

The quota is deliberately small because the goal is protocol validation:
three families × three repetitions × four calls per completed repetition.

## Observed live replay

The first controlled run used `stack:deepseek-v4-flash-1` and requested three
repetitions for each family. Two repetitions completed per family; one family
trial per family was unavailable because of HTTP `429`.

Across the six completed family trials:

- `list_order`: active 6/6 correct, passive 0/6, 0 false accepts;
- `string_transform`: active 6/6 correct, passive 0/6, 0 false accepts;
- `numeric_summary`: active 2/6 correct and 4 abstentions, passive 0/6,
  0 false accepts;
- 30 API calls, 35 attempts, and approximately `$0.00837` reported cost;
- one branch-specific call per arm in every completed trial.

The numeric family retains a genuine residual ambiguity (`max` versus `first`
on some inputs), so abstention is expected and preferable to guessing. This
is evidence that the policy transfers beyond arithmetic, while also showing
that active evidence does not guarantee full identification.

## Limitations

The task families and local rule sets are still compact research fixtures.
Passing this replay would show that the evidence policy transfers across
representations, not that the agent has solved general intelligence. The next
iteration should use independently generated sealed families and richer
typed tool schemas.