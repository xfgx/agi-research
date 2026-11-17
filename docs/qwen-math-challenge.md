# Qwen exact combinatorics challenge

## Task

The model was asked to count decimal sequences
`d_1,...,d_16`, with leading zeroes allowed, satisfying all of:

1. adjacent digits are different;
2. the digit sum is `72`;
3. exactly `8` digits are even;
4. the represented integer is divisible by `37`.

The challenge is deliberately exact. A plausible derivation is not accepted
unless its integer answer matches an independent verifier.

## Independent verification

`evals/live_qwen_math_challenge.py` computes the answer in two separate ways:

- an iterative dynamic program over `(last_digit, sum, even_count, remainder)`;
- a memoized recursive recurrence over the same state variables.

The two local implementations agreed before any model result was considered.
The evaluator never sends the verifier's answer to Qwen and does not retain
the model's raw response.

## Live results

The model was `stack:qwen3-5-397b-1`, using one bounded Adaption API call.

| Variant | Model status | Structured answer | Exact match |
| --- | --- | --- | --- |
| Length 24 | gateway timeout (`504`) | unavailable | not measured |
| Length 16 | completed | valid integer | **false** |

For the length-16 task, Qwen returned a structured answer and a 323-character
derivation, but the answer did not match the independently computed count.
The length-24 timeout is retained separately as a resource/complexity result.

The aggregate artifacts are
`artifacts/live_qwen_math_challenge_n16.json` and
`artifacts/live_qwen_math_challenge_n24_timeout.json`. API keys and raw model
responses are not stored.

## Interpretation

This is a negative capability result. The model can produce a syntactically
valid mathematical response, but it did not solve this exact constrained
counting problem. The failure is not evidence that Qwen cannot do mathematics
in general; it is evidence that this bounded run did not establish reliable
exact reasoning at this difficulty.

For an AGI-relevant claim, the next mathematical evaluation would need a
pre-registered family of problems, difficulty levels, independent proof or
program verifiers, and random/heuristic baselines. One problem, whether
solved or not, cannot establish AGI.