# Qwen information-gain self-correction

## Background

The project separates a model proposal from a locally verified claim. In the
previous information-gain experiment, Qwen saw a prior over hidden mechanisms
and several probes. The verifier computed expected entropy reduction per unit
cost and accepted only the best probe. Qwen repeatedly preferred one probe,
while a simple partition-count heuristic selected the exact optimum.

This experiment asks a narrower follow-up question: can feedback that a
choice was suboptimal cause the model to repair its strategy on a fresh
holdout? The feedback does not reveal the correct probe or its score.

## Intuition

Self-correction is stronger than retrying the same answer. A useful repair
should revisit the prior, outcome partitions, and costs, then produce a
different choice when the first choice was wrong. The evaluator therefore
records both choices and accepts only the second choice when it is globally
optimal under the exact entropy calculation.

> **Important boundary:** feedback-driven correction is not autonomous goal
> formation. The prior, probe set, information-gain objective, and holdout
> generator remain researcher-defined.

## Code

`evals/live_qwen_information_gain_correction.py` implements:

1. four fresh episodes with six hidden mechanisms;
2. deterministic binary outcomes and explicit probe costs;
3. exact expected posterior entropy calculation;
4. a generic coordinate-free partition heuristic and random control;
5. two bounded Qwen calls per episode;
6. fail-closed handling for missing or malformed probe identifiers.

The second prompt contains only the feedback that the previous choice was not
utility-optimal. Raw provider responses are not persisted.

## Verification

The local verifier was compiled and exercised before the live run. The live
run used Qwen only and bounded retries.

| Measure | Result |
| --- | ---: |
| Qwen corrected choice exactly optimal | 1/4 |
| heuristic exactly optimal | 4/4 |
| random control exactly optimal | 1/4 |

The one accepted Qwen episode was already optimal on the first choice, so no
actual repair was demonstrated. Two episodes repeated the wrong
`probe_alpha`; one episode had no parseable first response after bounded
retries and therefore could not enter the correction phase.

The machine-readable artifact is
`artifacts/live_qwen_information_gain_correction.json`.

### Manual QA

1. Run `python -m py_compile evals/live_qwen_information_gain_correction.py`.
2. Run the module with a bounded `ADAPTION_API_KEY`.
3. Confirm that every row contains an exact oracle and both baseline scores.
4. Confirm that a missing first response is not counted as a successful
   correction.
5. Confirm that the accepted result requires the corrected utility to equal
   the local oracle utility.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Reveal the correct probe after the first call | Measures learning from explicit labels | No longer tests strategic self-correction |
| Give Qwen the exact entropy scores | Easier diagnosis of arithmetic errors | Confounds strategy repair with direct score following |

The chosen protocol gives weaker assistance and therefore measures a harder,
though still narrow, capability.

## Suggested people to talk to

- A researcher responsible for the active-hypothesis evaluator should review
  whether the probe generator provides enough structural diversity.
- A reliability engineer familiar with the Qwen response adapter should review
  the distinction between malformed output and a genuine strategic failure.

## Quiz

<details>
<summary>1. What does the exact verifier accept?</summary>

Only a corrected probe whose expected information gain per cost equals the
global local optimum. A plausible explanation is insufficient.
</details>

<details>
<summary>2. Why is “the previous choice was suboptimal” deliberately weak feedback?</summary>

It tells the model that repair is needed without leaking the target probe or
its score.
</details>

<details>
<summary>3. What does the 1/4 result prove?</summary>

Only that one of four bounded episodes ended with an optimal probe. It does not
prove general self-correction or AGI.
</details>

<details>
<summary>4. Why is the heuristic comparison necessary?</summary>

Without it, a model score could look impressive even when a simple
non-model strategy solves the same finite evaluator.
</details>

<details>
<summary>5. Why is the accepted episode not evidence of successful repair?</summary>

The first Qwen choice was already optimal in that episode; the second call
did not recover a previously wrong choice.
</details>