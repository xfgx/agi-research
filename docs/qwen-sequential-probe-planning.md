# Qwen sequential probe planning

## Background

The previous experiments tested one information-seeking intervention at a
time. This experiment asks whether the model can plan a short open-loop
sequence: select two distinct probes before seeing either outcome.

The environment gives a prior over hidden mechanisms, deterministic outcomes
for each probe, and a cost. The exact evaluator computes the expected
posterior entropy after the pair of observations and divides the information
gain by total cost.

## Intuition

A good two-step plan is not necessarily the two individually best probes.
The first probe can make the second redundant, while a slightly weaker first
probe can create a complementary partition. The verifier therefore evaluates
the joint outcome pair, not two independent scores.

> **Scope:** this is a finite active-learning test. The prior, probes,
> objective, and horizon are researcher-defined; it is not an AGI test.

## Code

`evals/live_qwen_sequential_probe_planning.py`:

- creates four finite episodes with six hidden mechanisms;
- enumerates all ordered pairs of distinct probes;
- computes expected entropy reduction per total cost;
- compares Qwen with a partition-count heuristic and deterministic random;
- rejects duplicates, malformed plans, and unavailable responses.

The API request is bounded to two transport attempts per episode, and raw
responses are not saved.

## Verification

Local compilation and exact oracle checks were run before the live call.

| Measure | Result |
| --- | ---: |
| Qwen globally optimal two-probe plans | 0/4 |
| heuristic globally optimal plans | 4/4 |
| random control globally optimal plans | 1/4 |

Qwen returned a non-optimal pair on three episodes and repeated the same probe
in one episode, which is rejected by the local contract. This is a negative
result for the current two-step planning prompt, not proof that Qwen cannot
plan sequential experiments in other settings.

Artifact:
`artifacts/live_qwen_sequential_probe_planning.json`.

### Manual QA

1. Compile the evaluator with `python -m py_compile`.
2. Recompute each oracle by enumerating the six ordered pairs.
3. Confirm that equal probe identifiers produce `-inf` utility.
4. Confirm that only exact global utility matches are accepted.
5. Confirm that missing model output remains a failure.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Reveal the first outcome before selecting probe two | Tests adaptive policy execution | Does not test open-loop planning |
| Score each probe independently | Simpler evaluator | Misses redundancy and complementarity |

The chosen joint verifier is stricter and tests the planning property directly.

## Suggested people to talk to

- An active-learning researcher should review whether entropy-per-cost is an
  appropriate proxy for useful intervention.
- A reliability engineer should review the duplicate-plan and malformed-output
  handling.

## Quiz

<details>
<summary>1. Why is the score computed over outcome pairs?</summary>

Because the value of the second probe depends on what the first probe already
distinguishes; independent scores can reward redundant probes.
</details>

<details>
<summary>2. What does 0/4 Qwen acceptance show?</summary>

Only that this bounded prompt and model run did not find an exact plan on these
four finite episodes.
</details>

<details>
<summary>3. Why are duplicate probes rejected?</summary>

Repeating an identical deterministic observation adds no new information and
violates the two-distinct-interventions contract.
</details>

<details>
<summary>4. Why is the heuristic baseline important?</summary>

It shows whether the finite task is already solved by a simple non-model
strategy, preventing inflated interpretation of the model result.
</details>

<details>
<summary>5. Does this experiment demonstrate autonomous goals?</summary>

No. The information-gain objective and all candidate actions are supplied by
the researcher.
</details>