# Qwen black-box optimization

## Background

The earlier experiments supplied explicit optimization semantics such as
coverage or partition. This test removes that structure. Qwen sees only a
fixed-dimensional binary vector space and may query a hidden objective on a
chosen vector. The objective contains hidden linear and pairwise interactions.

## Intuition

Black-box optimization requires proposing diverse candidates, learning from
scores, and retaining the best observation. The evaluator does not expose the
formula, gradients, or optimum. It accepts only if the best vector observed
within the query budget reaches the independently enumerated optimum.

> **Boundary:** the space is finite and tiny (`2^6` vectors), so this is a
  capability probe, not an AGI demonstration.

## Code

`evals/live_qwen_black_box_optimization.py`:

- creates three hidden pseudo-Boolean objectives;
- permits six score queries per episode;
- sends only the observed vector/score history back to Qwen;
- compares with random sampling and coordinate hill-climbing;
- enumerates the full space only inside the local evaluator.

Provider responses are reduced to vector metadata. Raw responses and the API
key are not stored.

## Verification

The evaluator compiled and exact optima were computed before the live run.

| Measure | Result |
| --- | ---: |
| Qwen reached exact optimum | 0/3 |
| random best score reached optimum | 0/3 |
| coordinate hill-climbing reached optimum | 3/3 |

Qwen made six API calls in every episode but repeated the same vector, leaving
`unique_queries = 1` each time. Its best scores were 10/14, 11/18, and -3/19.
This is a concrete negative result for score-only black-box search, not a
claim that the base model cannot optimize when given a different interface.

Artifact:
`artifacts/live_qwen_black_box_optimization.json`.

### Manual QA

1. Compile with `python -m py_compile`.
2. Confirm that Qwen never receives the hidden objective coefficients.
3. Confirm that each score is generated only after the proposed vector.
4. Confirm that repeated vectors consume budget and are not silently deduped.
5. Confirm that the exact optimum is used only by the local verifier.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Expose objective coefficients | Tests symbolic optimization | No longer black-box |
| Give a gradient or mutation operator | Better search efficiency | Adds privileged structure not available here |

The score-only interface is intentionally minimal and exposes the current
search limitation clearly.

## Suggested people to talk to

- A black-box optimization researcher should review whether six queries are
  enough to separate exploration from exploitation.
- A model-tooling engineer should review why repeated structured requests did
  not produce diverse vectors.

## Quiz

<details>
<summary>1. What information did Qwen receive?</summary>

Only the history of queried six-bit vectors and their scalar scores.
</details>

<details>
<summary>2. What was the main observed failure?</summary>

Qwen repeated one vector in each episode, so it did not explore the space.
</details>

<details>
<summary>3. Why is hill-climbing a useful control?</summary>

It is a simple score-only search strategy that tests whether the finite task is
solvable without a language model.
</details>

<details>
<summary>4. Does 0/3 prove Qwen cannot do black-box optimization?</summary>

No. It is evidence about this prompt, interface, budget, and three objectives.
</details>

<details>
<summary>5. Why is this relevant to AGI research?</summary>

Persistent learning and exploration require using consequences to improve
future actions; this bounded test measures one narrow prerequisite.
</details>