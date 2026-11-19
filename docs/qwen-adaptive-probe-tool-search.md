# Qwen adaptive probe tool search

## Background

The calculator ablation gave Qwen the utility of every candidate pair and
achieved 4/4. That result did not show search: the complete answer table was
already available. This experiment exposes a narrower tool instead. Qwen may
query the utility of one proposed pair, receives only that score, and has four
bounded opportunities to search.

## Intuition

An agent should use partial observations to explore a finite search space,
remember tested candidates, and improve its best-so-far plan. The local
evaluator accepts the best pair found by the model, but compares it against an
independent exhaustive oracle.

> **Boundary:** this is bounded tool-mediated search, not open-ended
> autonomy. The finite probe space, objective, tool and budget are fixed.

## Code

`evals/live_qwen_adaptive_probe_tool_search.py`:

- creates four fresh episodes;
- permits at most four pair queries per episode;
- returns only the exact score for the queried pair;
- tracks unique queries and invalid proposals;
- accepts only if the best observed score equals the exact oracle.

The provider sees the query history but never the unqueried score table or
oracle answer. Raw responses and the API key are not stored.

## Verification

The evaluator compiled and the exact oracle was checked before the live run.

| Measure | Result |
| --- | ---: |
| Qwen best observed plan equals oracle | 0/4 |
| Full score-table ablation | 4/4 |

Qwen used four unique queries in every episode but repeatedly concentrated on
the same poor region of the space. The score-only tool therefore did not
recover the planning ability shown when all scores were exposed.

Artifact:
`artifacts/live_qwen_adaptive_probe_tool_search.json`.

### Manual QA

1. Compile with `python -m py_compile`.
2. Confirm that each tool response contains only the selected pair's score.
3. Confirm that the oracle is not sent to Qwen.
4. Confirm that the best observed score, rather than the final response alone,
   is verified.
5. Confirm that the query count is bounded.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Expose the full score table | Diagnoses selection after computation | Does not test search |
| Return only better/worse feedback | Less information leakage | Harder to diagnose score arithmetic |

The score-only tool is a middle ground: it tests adaptive search while
providing reliable arithmetic.

## Suggested people to talk to

- A tool-use researcher should review whether four queries are enough for the
  finite search space.
- An evaluation engineer should review whether repeated candidate selection
  indicates a model policy issue or an interface parsing issue.

## Quiz

<details>
<summary>1. What did the tool reveal?</summary>

Only the exact utility of the pair Qwen requested, never unqueried utilities or
the oracle.
</details>

<details>
<summary>2. Why is 0/4 informative after the 4/4 ablation?</summary>

It separates selecting from a complete answer table from conducting a bounded
search through partial tool feedback.
</details>

<details>
<summary>3. What does “unique queries = 4” mean?</summary>

The model used the available query budget without repeating the exact same
ordered pair; it does not mean the queries were informative.
</details>

<details>
<summary>4. Why is the best observed plan verified?</summary>

The model's last proposal need not be its best proposal, so the evaluator
tracks the actual tool-observed candidates.
</details>

<details>
<summary>5. Does this test AGI?</summary>

No. It tests one bounded tool-search mechanism under a researcher-defined
finite objective.
</details>