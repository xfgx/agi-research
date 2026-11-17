# Qwen held-out world-model prediction

## Background

Action success does not by itself show a persistent world model. A stronger
test asks the model to predict the next public observation after an action,
using only an earlier public history. The evaluator reveals the answer only
after the prediction is frozen and compares the model with a smoothed-history
baseline.

The benchmark contains relational, numeric-dynamics, and protocol worlds.
Their hidden state is never sent to Qwen.

## Intuition

The model receives exhaustive public options for each case and returns a
probability vector. A useful world model should assign higher probability to
the held-out consequence than a history-frequency baseline. The comparison is
relative and scored by log-loss and top-1 accuracy.

> **Boundary:** this is held-out one-step prediction. It is evidence about
> predictive modeling, not evidence of AGI, planning, or consciousness.

## Code

`evals/live_qwen_world_model_heldout.py` reuses the public-case generator and
scoring contract but runs only `stack:qwen3-5-397b-1`. It evaluates the same
four held-out cases per world by default and stores aggregate scores only.
Set `LIVE_WORLDS=numeric_dynamics` to retry one world without spending calls
on the other mechanisms. `LIVE_CASE_OFFSET` selects a later contiguous slice
of the held-out cases for bounded retries.

## Verification

Local checks:

```text
python -m py_compile evals/live_qwen_world_model_heldout.py
all tests/test_*.py
```

The live run uses Qwen-only bounded API calls. Raw provider responses and the
API key are not persisted. Inspect per-world valid counts and compare Qwen
log-loss with `smoothed_history_log_loss`; unavailable cases must remain
explicit rather than being silently dropped.

Manual QA:

1. Confirm the model identifier is Qwen only.
2. Confirm hidden state and target options are evaluator-only.
3. Confirm every case is held out from the frequency baseline's training
   histories.
4. Compare log-loss and top-1 accuracy separately for all three worlds.
5. Repeat with more held-out cases and independent seeds before promotion.

### Bounded live result

The Qwen-only run used four cases per world and twelve API calls. Qwen was
worse than the smoothed-history baseline on the fully valid relational and
protocol sets. Numeric dynamics produced one valid response with lower loss,
but three requests were unavailable, so that number is not a stable estimate.
The aggregate artifact is
`artifacts/live_qwen_world_model_heldout.json`; raw responses and the API key
are not stored.

A separate numeric-only offset retry returned 2/2 valid responses with Qwen
log-loss 0.4278 versus baseline 1.7643 and top-1 accuracy 1.0. It uses only
two cases and is therefore diagnostic, not a promotion result. Its artifact
is `artifacts/live_qwen_numeric_retry_offset2.json`.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Option prediction (this change) | Bounded, auditable, and comparable across worlds | Only one-step prediction; options simplify the output space |
| Long recursive rollout | Tests compounding world-model errors | More expensive and harder to distinguish model error from evaluator error |

## Suggested people to talk to

A forecasting reviewer should audit the train/test split and leakage checks.
A world-model reviewer should verify that option construction does not expose
hidden state or the target index.

## Quiz

<details>
<summary>1. What does Qwen receive?</summary>

Only public history, the next action, and exhaustive public outcome options.
</details>

<details>
<summary>2. What is the primary baseline?</summary>

A smoothed public-history frequency model trained on separate trajectories.
</details>

<details>
<summary>3. What is the primary metric?</summary>

Held-out log-loss, with top-1 accuracy reported separately.
</details>

<details>
<summary>4. Why is this not a planning test?</summary>

Each case asks for one next-observation distribution; no action sequence is
selected by the model.
</details>

<details>
<summary>5. What is still required?</summary>

More cases, independent seeds, recursive horizons, calibration checks, and
retention/interference ablations.
</details>