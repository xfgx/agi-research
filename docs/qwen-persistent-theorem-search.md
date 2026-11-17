# Persistent theorem-search loop

## Why persistence is different

An agent that works on a difficult problem should be able to preserve a
research state, ask for an adversarial critique, and revise its next
hypothesis. That is different from sending one prompt and treating prose as
a solution.

`evals/live_qwen_persistent_theorem_search.py` implements three roles:

1. generate a proof strategy;
2. attack the previous checkpoint as an adversarial referee;
3. synthesize only what survives criticism.

The intermediate checkpoint is passed in memory to the next call. Only
aggregate metadata is written to disk; raw model text is not retained.

## Safety and acceptance boundary

The loop is persistent across its bounded stages, not unbounded in resources.
Each API call has a timeout and the loop has a fixed maximum number of
iterations. This is necessary for reproducibility and does not prevent
research persistence; checkpoints can be resumed by a later run.

No model-labelled proof is accepted automatically. Formal verification for
the Riemann Hypothesis is not available in this runtime, so
`claim_accepted` remains false even if a model returns `candidate_proof`.

## Live result

The loop used Qwen `stack:qwen3-5-397b-1` and attempted one call. The provider
returned gateway `504` before the first checkpoint:

| Metric | Result |
| --- | ---: |
| Iterations completed | 0 |
| API calls | 1 |
| Status | unavailable (`504`) |
| Claim accepted | false |
| Formal verification | unavailable |

This is not evidence that Qwen searched indefinitely or solved anything. It
shows that persistent theorem search needs a resumable transport/checkpoint
layer before multi-stage reasoning can be evaluated fairly.

## Retry/resume check

The transport was then rerun with three bounded attempts for the first role
and exponential backoff. All three attempts returned gateway `504`; zero
checkpoints were produced and no raw checkpoint text was written. The retry
aggregate is:

| Metric | Result |
| --- | ---: |
| Attempts for first role | 3 |
| Completed iterations | 0 |
| Status | unavailable (`504`) |
| Claim accepted | false |

This distinguishes transport persistence from intelligence persistence:
retries protect a run from transient failures, but they do not create
research progress when the provider never returns a checkpoint.

Aggregates:
`artifacts/live_qwen_persistent_theorem_search.json` and
`artifacts/live_qwen_persistent_theorem_search_retry.json`.

## Compact-checkpoint transport

To separate prompt-size pressure from provider availability, the loop was
changed to a short typed checkpoint contract and bounded
`max_output_tokens`. The first compact run reached three API calls, but only
the first checkpoint contained text; the referee and synthesis calls returned
empty checkpoint fields while labelling themselves `cannot_solve`. The
evaluator was tightened to reject empty checkpoints rather than count them as
reasoning progress.

The validated rerun therefore ended fail-closed:

| Metric | Result |
| --- | ---: |
| Status | `invalid_model_response` |
| Completed iterations | 0 |
| Invalid iteration | 1 |
| Reason | empty checkpoint or next hypothesis |
| Claim accepted | false |

This is the first concrete protocol result showing that a persistent loop
needs both transport retries and non-empty state validation. Neither the
504 run nor the empty-checkpoint run is evidence of solving the theorem.