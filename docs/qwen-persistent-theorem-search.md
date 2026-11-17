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

Aggregate artifact:
`artifacts/live_qwen_persistent_theorem_search.json`.