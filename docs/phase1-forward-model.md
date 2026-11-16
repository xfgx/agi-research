# Phase 1: prediction without a teacher

## Background

Phase 0 established a persistent world that returns consequences rather than
answers. Phase 1 adds the smallest predictive component that can be tested
without introducing a reward function or an exact-match teacher.

The model receives only:

```text
public history + a future action sequence
```

It predicts distributions over coarse public observation tokens. Evaluation
reveals what the world actually emitted, but the observed consequence is not
used to select or promote a model during the forecast.

## Intuition

Three systems receive the same held-out action sequences:

1. `HistoryForwardModel` estimates
   `P(next_observation | previous_observation, action)`.
2. `PersistenceBaseline` repeats the last observed token.
3. `shuffled_history` is the same model trained after permuting temporal
   contexts, breaking the history relationship while preserving the training
   budget and vocabulary.

The claim is deliberately relative. The history model is useful only if its
log-loss is strictly lower than both baselines on a fresh set of worlds and
action traces. Absolute correctness is not a valid acceptance criterion here.

## Code

- `src/forward_model.py`
  - canonical public observation tokens;
  - smoothed history-conditioned distributions;
  - recursive 24-step forecasts;
  - log-loss, top-1 accuracy, and expected calibration error;
  - persistence and shuffled-history baselines.
- `evals/phase1_forward_model.py`
  - bounded experiment runner.
- `tests/test_forward_model.py`
  - contract, normalization, horizon, and ablation checks.

The model has no reference to `_HiddenState`, `_audit_hidden_state`, or a
teacher callback. Actual observations are used only after forecasting to score
the held-out prediction.

## Verification

```bash
PYTHONPATH=src:evals python tests/test_forward_model.py
PYTHONPATH=src:evals python evals/phase1_forward_model.py
```

The default run uses 64 training episodes, 32 held-out episodes, 40 actions
per episode, and evaluates a 24-step forecast after an 8-step warmup.

The transition criterion is:

```text
history_model.log_loss <
    persistence.log_loss
and
history_model.log_loss <
    shuffled_history.log_loss
```

This is a criterion for relative predictive value, not proof of a correct
world model. The next commit must add freeze/reveal and relative promotion
without allowing the evaluation observations to influence the candidate after
the forecast has been committed.

## Limitations

This first model is a transparent smoothed categorical table, not a learned
neural representation. The public tokenization is hand-defined and the
relational world is still one domain. A passing result only shows that the
world has exploitable temporal regularities under this bounded protocol.