# Live sealed-family replay

## Scope

This stage replaces the three fixed family fixtures with seeded typed family
generation and an explicit quota controller. The generator creates sequence,
text, and record transformations with independently shuffled probe domains.

The API sees only a native typed tool request. Its returned operation and value
must match the sealed request exactly before the trusted local reference rule
can produce an observation.

## Controlled window

The runner enforces both:

- a maximum number of API calls;
- a maximum reported API cost.

Once the window is exhausted, the runner stops and records an unavailable
measurement. It does not silently continue with an unlimited budget.

## Reproduction

```text
ADAPTION_API_KEY="$(cat /path/to/key)" \
SEALED_MAX_CALLS=16 \
SEALED_MAX_COST=0.05 \
PYTHONPATH=src:evals \
python evals/live_sealed.py
```

The report contains only family digests and aggregate counters. It excludes
sealed task values, raw model responses, and credentials.

## Observed run

With seed `101`, one controlled window allowed at most 16 calls and `$0.05`.
The runner used 12 calls, stayed below the cost cap at approximately
`$0.00315`, and completed all three generated families:

- sealed sequence: active 3/3 correct, passive 0/3, 0 false accepts;
- sealed text: active 3/3 correct, passive 0/3, 0 false accepts;
- sealed record: active 3/3 correct, passive 0/3, 0 false accepts;
- no unavailable measurements.

Only digests are reported for the generated families. The result shows that
the same evidence policy transfers to list, string, and object-shaped inputs
inside one controlled quota window. It does not show that the generator is
independent of its implementation or that the model has general intelligence.

## Limitations

The current family generator is still trusted local code. It is independent
from the previous hand-designed fixtures in its seed and typed schemas, but it
is not yet an open-ended family-discovery system. Candidate families proposed
by a model must be schema-validated and interpreted by trusted reference
implementations; generated code must never be executed.