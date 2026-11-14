# Live passive versus active evidence

## Background

The local equal-budget test established the mechanism with an exact teacher.
The next risk is that the result depends on the teacher being perfect rather
than on the evidence policy.

This runner keeps task families sealed inside a deterministic generator and
asks the Adaption model for native calculator traces. The local restricted
interpreter remains the verifier; the model's prose is never treated as
ground truth.

## Protocol

Each completed repetition has:

1. two shared API calls for equal-operand multiplication examples;
2. one passive branch call for another aliased example;
3. one active branch call for the locally selected discriminating probe.

The branch-specific model-call budget is therefore exactly one call per arm.
Only verified native traces teach the corresponding VersionSpace. Both arms
are scored on the same hidden multiplication holdouts and one unseen addition
holdout.

HTTP failures and unavailable traces are excluded from capability scoring and
reported separately. Raw tasks, responses, and credentials are not written to
the repository.

## What this tests

The active arm should answer in-scope multiplication holdouts after spending
its one branch call on information-bearing evidence. The passive arm should
remain conservative because its extra equal-operand example leaves the
aliasing unresolved. Both arms should refuse the unseen addition without a
false admission.

This is a causal comparison of evidence policies at equal model-call budget,
not a general intelligence benchmark.

## Reproduction

```text
ADAPTION_API_KEY="$(cat /path/to/key)" \
LIVE_PA_REPS=20 \
PYTHONPATH=src:evals \
python evals/live_passive_active.py
```

The report includes completed repetitions, unavailable trials, API calls,
attempts, cost, branch budget, and separate passive/active correctness
counters.

## Observed live replay

A bounded replay requested 20 repetitions from
`stack:deepseek-v4-flash-1`. Six repetitions completed with both branch calls
available; fourteen repetitions were unavailable because of HTTP `429`.

On the 54 completed cases:

- passive: 0 correct, 54 abstentions, 0 false accepts;
- active: 48 correct, 6 abstentions, 0 false accepts;
- the six active abstentions were the unseen addition scope checks;
- each completed repetition used one branch-specific call per arm;
- 52 API calls and 79 total attempts were made;
- reported cost was about `$0.00577`.

The live result matches the offline mechanism direction, but the sample is
small because rate limiting made most repetitions unavailable. The unavailable
rows are excluded from capability scoring rather than counted as refusals.

## Limitations

The current sealed family is still arithmetic and the hidden ground truth is
exactly computable locally. A stronger experiment needs diverse sealed task
families, independent seeds, and a cost-normalized comparison across more
than one model.