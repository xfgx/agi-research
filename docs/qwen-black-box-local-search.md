# Qwen black-box local search

## Background

The score-only black-box evaluator showed that Qwen repeated one complete
vector. To separate vector formatting from search, this experiment changes the
action space: Qwen chooses one bit index to flip, and the runtime applies that
mutation and returns the new score.

## Intuition

The mutation interface removes the need to serialize a full candidate. A
useful controller should use the incumbent, compare scores after mutations,
and climb toward a better region. The local verifier still computes the
hidden objective and exact optimum independently.

> **Boundary:** this is a small local-search controller over six bits, not
> evidence of AGI or open-ended optimization.

## Code

`evals/live_qwen_black_box_local_search.py`:

- reuses three hidden pseudo-Boolean objectives;
- starts from the all-zero vector;
- permits six bit-flip actions per episode;
- returns the resulting score after each mutation;
- tracks the best observed state;
- compares with coordinate hill-climbing and random controls.

Invalid or missing actions consume budget and never become successful
certificates.

## Verification

The evaluator compiled before the live run.

| Measure | Result |
| --- | ---: |
| Qwen mutation search reached exact optimum | 0/3 |
| coordinate hill-climbing reached exact optimum | 3/3 |
| Qwen full-vector black-box search | 0/3 |

Qwen performed all six mutations in every episode but did not reach the
oracle. The mutation interface therefore did not recover directed search.

Artifact:
`artifacts/live_qwen_black_box_local_search.json`.

### Manual QA

1. Compile with `python -m py_compile`.
2. Confirm that the model receives only incumbent state and score history.
3. Confirm that the runtime flips exactly the requested bit.
4. Confirm that six actions are the maximum.
5. Confirm that the best observed score is independently checked.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Let Qwen submit complete vectors | More expressive action | Failed due repeated vectors |
| Use deterministic hill-climbing | Strong finite baseline | Does not test model-directed search |

The mutation interface is a controlled attempt to reduce the model's output
burden without granting extra knowledge.

## Suggested people to talk to

- A black-box optimization researcher should review whether the mutation
  action needs an explicit accept/reject operation.
- A tool-interface engineer should review whether the score feedback is
  presented in a sufficiently stable stateful format.

## Quiz

<details>
<summary>1. What changed from full-vector search?</summary>

Qwen selected only a bit index; the runtime applied the mutation.
</details>

<details>
<summary>2. What was the result?</summary>

Zero of three Qwen episodes reached the exact optimum.
</details>

<details>
<summary>3. Why compare with hill-climbing?</summary>

It confirms that the finite objective can be solved with the same mutation
budget by a simple deterministic controller.
</details>

<details>
<summary>4. Does the result prove the model has no optimization ability?</summary>

No. It is evidence about this bounded interface and objective set.
</details>

<details>
<summary>5. Why is the effect boundary preserved?</summary>

The model only proposes a bit flip; the local runtime applies it and verifies
the resulting state and score.
</details>