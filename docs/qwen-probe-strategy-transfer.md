# Qwen probe-strategy transfer

## Background

The sequential probe evaluator asks for a two-probe plan that maximizes joint
expected information gain per total cost. Earlier zero-shot runs showed poor
performance, so this experiment tests whether the model can transfer the
strategy from worked examples to new probe tables.

## Intuition

The demonstrations provide the same kind of evidence a learner might obtain
from prior episodes: a prior, outcome partitions, costs, and an exact
successful plan. The four test episodes use new priors and outcome tables.
Acceptance still comes only from an independent exhaustive verifier.

> **Boundary:** this is few-shot strategy transfer, not self-generated
> objectives or AGI. The objective and representation are supplied by the
> evaluator.

## Code

`evals/live_qwen_probe_strategy_transfer.py`:

- creates two demonstrations and four independent holdout episodes;
- asks Qwen for an ordered pair of distinct probes;
- computes the exact joint entropy/cost score locally;
- compares with a partition-count heuristic and deterministic random control;
- retains only metadata, never raw provider responses or the API key.

## Verification

The evaluator compiled successfully and the local oracle was checked by
enumerating all ordered pairs.

| Measure | Result |
| --- | ---: |
| Qwen exact holdout plans | 2/4 |
| heuristic exact holdout plans | 4/4 |
| deterministic random exact plans | 1/4 |

Two Qwen episodes produced no parseable plan after bounded retries. The
accepted plans were exact according to the local verifier, but Qwen did not
beat the simple heuristic.

Artifact:
`artifacts/live_qwen_probe_strategy_transfer.json`.

### Manual QA

1. Compile with `python -m py_compile`.
2. Recompute demonstration and holdout oracles locally.
3. Confirm that a plan is accepted only when its utility equals the oracle.
4. Confirm that invalid or missing plans are counted as failures.
5. Compare Qwen against both baselines, not against zero alone.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Train a separate policy on many episodes | Tests statistical learning | Adds a learned component and training confounds |
| Give the model the entropy formula directly | Tests arithmetic execution | Removes the strategy-induction component |

Few-shot demonstrations are a bounded intermediate test between zero-shot
prompting and a separately trained policy.

## Suggested people to talk to

- An active-learning researcher should review whether the demonstrations
  contain enough variation to support a genuine transfer claim.
- An evaluation engineer should review parse failures separately from wrong
  plans so transport and reasoning failures are not conflated.

## Quiz

<details>
<summary>1. What is held out?</summary>

The priors and outcome tables, not the objective or probe representation.
</details>

<details>
<summary>2. Why is the heuristic comparison necessary?</summary>

Because a model can score above random while still being weaker than a simple
non-model strategy.
</details>

<details>
<summary>3. What does 2/4 establish?</summary>

Two exact certificates were produced on this bounded holdout. It does not
establish autonomous strategy invention or AGI.
</details>

<details>
<summary>4. Why do invalid responses remain failures?</summary>

The protocol measures usable autonomous output, not only latent reasoning.
</details>

<details>
<summary>5. Does few-shot transfer remove researcher dependence?</summary>

No. The researcher still defines the objective, representation, examples, and
verifier.
</details>