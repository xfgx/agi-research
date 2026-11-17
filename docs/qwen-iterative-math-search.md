# Persistent correction on an exactly verifiable task

## Purpose

The Riemann Hypothesis experiment established an important negative result:
Qwen either timed out or correctly declined to claim a proof. It did not,
however, give us a task on which a persistent correction cycle could be
measured end to end.

`evals/live_qwen_iterative_math_search.py` supplies that missing control. It
asks Qwen to solve a finite, exact counting problem, then gives it at most two
further correction passes after an independent verifier rejects a candidate.
The verifier never reveals its numeric answer. A run is accepted only when
two independent local implementations agree and the current Qwen candidate
matches them.

## Contract

The task counts length-16 decimal sequences with different adjacent digits,
digit sum 72, exactly eight even digits, and remainder zero modulo 37. The
local reference count is computed twice:

```text
state = (position, last_digit, digit_sum, even_count, remainder_mod_37)
```

One implementation iterates the state map; the other evaluates a memoized
recursive recurrence. The two results must agree before any live result is
considered.

The Qwen loop is explicitly bounded to three calls. It is a correction
experiment, not an infinite process and not an AGI claim. It keeps only
aggregate metadata in the artifact: attempt number, type validity, recurrence
length, verifier match, and latency. Raw provider responses and API keys are
not stored.

## Verification

The local verifier was run before the live call:

| Verifier | Count |
| --- | ---: |
| Iterative DP | `940105436449` |
| Memoized recurrence | `940105436449` |
| Agreement | `true` |

The live evaluator accepts a candidate only on exact equality with this
independently computed value. A syntactically valid but wrong answer remains
rejected; repeated attempts do not turn a wrong answer into progress.

## Live result

The fresh Qwen-only run made one bounded API call. The provider returned no
structured `submit_exact_candidate` payload, so the evaluator stopped
fail-closed before counting an attempt:

| Metric | Result |
| --- | ---: |
| API calls | `1` |
| Attempts completed | `0` |
| Status | `invalid_model_response` |
| Local verifiers agree | `true` |
| Claim accepted | `false` |

This is a protocol/availability result, not a mathematical result. It does
not show that Qwen solved or failed the count; it shows that this particular
response could not be admitted to the certificate path. The aggregate is in
`artifacts/live_qwen_iterative_math_search.json`.

A second run added a bounded two-try transport retry per stage. Both calls
still returned no structured candidate, so it also stopped before an attempt:

| Metric | Retry result |
| --- | ---: |
| API calls | `2` |
| Attempts completed | `0` |
| Status | `invalid_model_response` |
| Local verifiers agree | `true` |
| Claim accepted | `false` |

This retry result is in
`artifacts/live_qwen_iterative_math_search_retry.json`. The fail-closed
interpretation is unchanged: no candidate means no mathematical conclusion.

## Interpretation

This experiment measures whether bounded feedback helps on a finite exact
task. It does not establish theorem proving, open-ended research, or AGI.
For the Millennium problem, no comparable complete verifier is available in
this repository, so a model-produced proof must remain unaccepted until a
formal checker or independently checkable certificate exists.