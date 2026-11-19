# Qwen probe-label invariance

## Background

Earlier information-gain runs showed a strong tendency to select
`probe_alpha`. That can be either a genuine reasoning failure or a
representation shortcut. This experiment changes the presentation order and
randomly permutes probe labels on fresh episodes while keeping the exact
entropy verifier unchanged.

## Intuition

A transferable strategy should follow costs, priors, and outcome partitions,
not the spelling or position of a candidate. If performance changes under a
label permutation, the representation is carrying information unrelated to
the intended task.

> **Boundary:** invariance is necessary for robust transfer, not sufficient
> for AGI. The task objective and all candidate probes remain fixed by the
> evaluator.

## Code

`evals/live_qwen_probe_label_invariance.py`:

- generates four fresh episodes;
- independently shuffles labels and display order per episode;
- asks for two distinct probes;
- verifies joint expected information gain per total cost exactly;
- compares against partition-count and random controls.

Only response metadata is stored; raw provider responses and the API key are
not persisted.

## Verification

The evaluator compiled and the local oracle was recomputed before the live
run.

| Measure | Result |
| --- | ---: |
| Qwen exact plans | 0/4 |
| heuristic exact plans | 4/4 |
| deterministic random exact plans | 0/4 |

Qwen proposed `probe_alpha` in three completed episodes and produced no
parseable plan in the fourth after bounded retries. The label and order
permutation therefore did not recover the missing planning capability.

Artifact:
`artifacts/live_qwen_probe_label_invariance.json`.

### Manual QA

1. Compile the evaluator with `python -m py_compile`.
2. Inspect the per-episode presented order and confirm it differs.
3. Recompute the exact oracle from the recorded metadata.
4. Confirm that accepted status depends on utility, not probe name or order.
5. Treat invalid output as failure rather than silently selecting a fallback.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Keep labels fixed | Easier to compare runs | Cannot detect positional shortcuts |
| Use opaque numeric IDs | Stronger anti-name control | Still leaves ordering shortcuts |

Permutation is a low-cost diagnostic that preserves the original semantics.

## Suggested people to talk to

- An evaluation researcher should review whether the permutation generator is
  independent of the probe outcome table.
- An interface engineer should inspect why structured tool calls and fallback
  parsing differ across difficulty levels.

## Quiz

<details>
<summary>1. What changed between this run and the earlier run?</summary>

Probe labels and presentation order were permuted on fresh episodes; the exact
objective and verifier were unchanged.
</details>

<details>
<summary>2. What did Qwen achieve?</summary>

Zero of four exact plans, with one additional invalid response after bounded
retries.
</details>

<details>
<summary>3. Why is the heuristic comparison needed?</summary>

It distinguishes a model reasoning improvement from a finite task that a
simple partition rule already solves.
</details>

<details>
<summary>4. Does the result prove a positional-bias cause?</summary>

No. It rules out one possible repair; the root cause of the Qwen failure is
still not established.
</details>

<details>
<summary>5. Is label invariance sufficient for AGI?</summary>

No. It is only one robustness property required for transfer.
</details>