# Qwen recursive world-model prediction

## Background

One-step prediction can hide compounding error. A stronger test freezes an
initial public history and asks Qwen to forecast several future consequences
without seeing intermediate observations.

## Intuition

For each case, Qwen receives a four-step action sequence and exhaustive public
outcome options for every step. The evaluator reveals none of the actual
intermediate observations until scoring. This measures open-loop recursive
prediction rather than teacher-forced next-token recall.

## Code

`evals/live_qwen_recursive_world_model.py` runs Qwen-only four-step forecasts
on relational, numeric-dynamics, and protocol worlds. It reports log-loss,
top-1 accuracy, and ten-bin expected calibration error (ECE). A smoothed
history model is recursively rolled out on the same cases.

## Verification

Local checks:

```text
python -m py_compile evals/live_qwen_recursive_world_model.py
all tests/test_*.py
```

The evaluator stores only aggregate metrics. It records unavailable requests
explicitly and never stores raw responses or the API key.

Bounded live run (Qwen, four cases per world, horizon four):

| World | Smoothed baseline log-loss | Qwen log-loss | Qwen top-1 | Valid steps | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relational | 1.1089 | 0.7854 | 0.6875 | 16/16 | 0/4 |
| Protocol | 0.5778 | 0.6684 | 0.6250 | 16/16 | 0/4 |
| Numeric dynamics | 2.6571 | — | — | 0/16 | 4/4 |

The run used one request per case (12 bounded requests total). Qwen improved
on the relational recursive baseline but was worse on protocol; all numeric
requests returned HTTP 504 and therefore provide no model result. This is
mixed live evidence, not an AGI result and not evidence for a persistent
world model. The numeric unavailability is reported as missing data rather
than imputed performance.

The evaluator now accepts `LIVE_WORLDS`, `LIVE_CASES_PER_WORLD`, and
`LIVE_HORIZON` for bounded diagnosis. A one-case, horizon-one numeric retry
returned one valid Qwen response: log-loss 2.0600 versus baseline 2.4575,
with top-1 accuracy 0.0 for both. A separate four-case horizon-one retry
returned four HTTP 504 responses. These contradictory availability outcomes
are provider instability, not evidence of a numeric capability; the retry
artifacts retain both results separately.

Additional Qwen horizon sweep on relational and protocol worlds (four cases per
world, all requests available):

| Horizon | World | Baseline NLL | Qwen NLL | Qwen top-1 | Qwen ECE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Relational | 1.1048 | **0.9018** | 0.50 | 0.3950 |
| 1 | Protocol | 0.1828 | 0.4304 | 1.00 | 0.3250 |
| 2 | Relational | 0.8547 | **0.6875** | 0.625 | 0.1625 |
| 2 | Protocol | 0.3844 | 0.5313 | 0.75 | 0.2188 |

The relational improvement is reproduced at horizons 1 and 2, while protocol
remains worse than its baseline at both horizons. This is evidence about
bounded prompt forecasting on two synthetic worlds, not generalization to
unseen domains or AGI.

Longer-horizon diagnostic (two cases per world, all requests available):

| Horizon | World | Baseline NLL | Qwen NLL | Qwen top-1 | Qwen ECE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Relational | 0.5683 | 0.7485 | 0.625 | 0.3500 |
| 4 | Protocol | 0.6299 | 1.1401 | 0.500 | 0.3750 |
| 8 | Relational | 0.7846 | **0.6361** | 0.750 | 0.2156 |
| 8 | Protocol | 0.5702 | 7.2237 | 0.625 | 0.3719 |

The longer sweep is not monotonic: the small relational sample is better at
horizon 8 but worse at horizon 4, while protocol degrades sharply at horizon
8. These two-case results are diagnostics of compounding prompt-forecasting
error and should not be treated as a capability estimate.

Manual QA:

1. Confirm no intermediate test observations enter the Qwen prompt.
2. Confirm the four future actions are fixed before prediction.
3. Compare Qwen and baseline log-loss at the same horizon.
4. Compare ECE separately from accuracy; confident errors matter.
5. Repeat at horizons 1, 2, 4, and 8 with independent cases.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Joint open-loop forecast (this change) | Measures compounding uncertainty in one bounded call | Joint output can hide per-step reasoning |
| Sequential re-prompting | Makes each forecast state explicit | Risks leaking actual observations and changes the call budget |

## Suggested people to talk to

A forecasting reviewer should audit the freeze boundary and calibration
calculation. A world-model reviewer should verify that recursive options are
constructed from public observations only.

## Quiz

<details>
<summary>1. What does “recursive” mean here?</summary>

The model forecasts multiple future steps without receiving the realized
intermediate observations.
</details>

<details>
<summary>2. What is the main error signal?</summary>

Held-out log-loss, supplemented by top-1 accuracy and calibration error.
</details>

<details>
<summary>3. Why report calibration?</summary>

A model can have reasonable accuracy while being dangerously overconfident on
its wrong predictions.
</details>

<details>
<summary>4. What baseline is used?</summary>

A recursively rolled-out smoothed public-history model on the same cases.
</details>

<details>
<summary>5. Does a positive result prove AGI?</summary>

No. It is evidence about bounded predictive modeling only.
</details>