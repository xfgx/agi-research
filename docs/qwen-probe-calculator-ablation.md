# Qwen calculator-assisted probe planning

## Background

Zero-shot and few-shot Qwen runs failed to plan two-step information probes
reliably, while a simple heuristic solved the finite evaluator. One possible
confound is arithmetic: the model must compare twelve expected
entropy-per-cost values. This ablation supplies those values from a verified
local calculator and asks Qwen only to select the maximum.

## Intuition

An autonomous system should be able to delegate reliable arithmetic to a
trusted tool. If performance recovers, that identifies a useful architecture
boundary: reasoning chooses among checked results, while deterministic
computation performs exact scoring.

> **Limitation:** this is not a demonstration of intrinsic general
> intelligence. The calculator receives the full finite search space and
> returns every candidate utility, including the optimum.

## Code

`evals/live_qwen_probe_calculator_ablation.py`:

- generates four fresh probe episodes;
- computes all ordered-pair utilities locally;
- sends the verified table of utilities to Qwen;
- checks the returned pair against the independent oracle;
- bounds transport retries and stores no raw responses.

The model is not allowed to invent or recompute scores in the prompt
contract; it selects from verified values.

## Verification

Local compilation and oracle recomputation completed before the live run.

| Protocol | Exact plans |
| --- | ---: |
| Earlier zero-shot sequential planning | 0/4 |
| Calculator-assisted Qwen ablation | 4/4 |

The assisted result is a real positive tool-use result, but it must not be
described as autonomous discovery: the calculator performed the exhaustive
candidate evaluation and exposed the complete score table.

Artifact:
`artifacts/live_qwen_probe_calculator_ablation.json`.

### Manual QA

1. Compile with `python -m py_compile`.
2. Confirm that the local calculator enumerates all ordered distinct pairs.
3. Confirm that Qwen receives only numeric candidate utilities.
4. Confirm that the local verifier independently recomputes the selected pair.
5. Compare the result with the zero-shot baseline rather than reporting 4/4
   in isolation.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Let Qwen call a calculator adaptively | Tests tool routing and search cost | Adds another protocol and call-budget confound |
| Give Qwen only the entropy formula | Tests arithmetic reasoning | Does not isolate delegation from calculation |

The chosen ablation is intentionally diagnostic: it isolates selection after
exact computation has been supplied.

## Suggested people to talk to

- A tool-use researcher should review whether exposing the complete utility
  table makes the selection task too trivial.
- An evaluation engineer should review the independence of the local
  recomputation from the model-visible table.

## Quiz

<details>
<summary>1. What caused the 4/4 result?</summary>

Qwen selected from a complete table of locally verified candidate utilities;
the calculator did the exhaustive evaluation.
</details>

<details>
<summary>2. Why is this not evidence of AGI?</summary>

The objective, finite candidate space, exact calculator, and verifier were all
researcher-defined.
</details>

<details>
<summary>3. What hypothesis does this ablation test?</summary>

Whether earlier failures were partly caused by utility-calculation errors or
uncertainty rather than inability to select a known best result.
</details>

<details>
<summary>4. Why is independent recomputation still required?</summary>

It prevents a malformed or hallucinated model-selected pair from being
accepted merely because it appears in the supplied table.
</details>

<details>
<summary>5. What is the next stronger test?</summary>

Give the agent bounded access to the calculator, measure tool calls and costs,
and test it on new candidate spaces without exposing the complete answer
table.
</details>