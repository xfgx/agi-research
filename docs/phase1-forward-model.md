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
  - separate teacher-forced diagnostic scores;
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
history_model.log_loss < action_only.log_loss
and
history_model.log_loss < persistence.log_loss
and
history_model.log_loss <
    shuffled_history.log_loss
```

## Cross-world negative result

The initial persistence/shuffled comparison is not strong enough by itself.
Adding an action-only model—which preserves the action distribution but
removes temporal context—changes the conclusion:

```text
history-conditioned rollout < persistence       yes
history-conditioned rollout < shuffled history  yes
history-conditioned rollout < action-only       no
```

The same failure appears in the second numeric-dynamics world. With 64
training and 32 held-out episodes, the history model had log-loss `1.2597`
versus `0.9169` for action-only in the relational world, and `3.5338` versus
`2.8777` in numeric dynamics. The Phase 1 capability gate is therefore
`passed=false`.

The cross-world evaluator now separates two diagnostics:

- `teacher_forced_history_gain_vs_shuffled`: whether realized public history
  contains predictive information;
- `recursive_history_penalty_vs_teacher_forced`: how much is lost when the
  model feeds its own predictions back instead of receiving realized history.

The default run shows positive teacher-forced history gain in all three worlds
(`0.0241`, `1.2407`, and `0.1532` log-loss respectively for relational,
numeric, and protocol), but that information is not converted into a winning
24-step recursive model. This points to state/belief tracking and error
recovery as the next technical problem, not simply more data or temperature
scaling.

This is the intended scientific outcome: the implementation is not allowed to
claim that history is useful merely because it beats a weak persistence
baseline. No synthesis or goal-generation phase should be promoted on this
result. The next model revision must explain or remove this deficit and then
repeat the same ablations.

## Oracle-state ceiling

Before implementing a belief model, the experiment measures an evaluator-only
ceiling. For each held-out transition, the evaluator uses the complete hidden
world state and the world's transition law to construct the exact one-step
observation distribution. The agent never receives this distribution, the
hidden state, or the audit hook; this path cannot promote a model or affect the
world.

The bounded run uses 64 training episodes and 32 held-out episodes per world,
with 40 random actions per episode. Mean teacher-forced negative log-likelihood
is:

| world | evaluator-only oracle | action-only | history |
| --- | ---: | ---: | ---: |
| relational | `0.1157` | `0.8958` | `1.2436` |
| numeric dynamics | `0.9554` | `2.7938` | `2.5756` |
| protocol | `0.0835` | `0.6125` | `0.4713` |

The oracle beats action-only in all three worlds. This is a sanity ceiling, not
a capability result: it demonstrates that the environments contain one-step
predictive structure which a state-aware model could exploit. The gap between
this ceiling and the public-history model is evidence that the next bottleneck
is inference and uncertainty over latent state, rather than an absence of all
predictable dynamics. It does not show that a learned belief model can close
the gap.

The first implementation deliberately uses the evaluator's transition
distribution rather than a sparse lookup over hidden-state features. The latter
is not a valid ceiling because unseen feature combinations can receive an
arbitrary fallback distribution. The oracle diagnostic is therefore kept
separate from all agent-facing APIs and from acceptance.

## Bayes-filter ceiling

The next diagnostic asks whether the oracle advantage is recoverable from
history at all. `FinitePriorBayesFilter` knows the exact transition branches
and emission function of each world, but not which initial hidden state was
sampled. Its declared evaluator prior is the 32 initial seeds `0..31`; the
held-out episodes are sampled from that same prior. The filter is therefore
exact for this finite prior, not an approximation disguised as a learned
model.

On the same held-out transitions, the teacher-forced scores were:

| world | oracle-state | Bayes filter | action-only | history |
| --- | ---: | ---: | ---: | ---: |
| relational | `0.1198` | `0.2381` | `0.9258` | `1.3780` |
| numeric dynamics | `0.9486` | `0.9608` | `2.9419` | `3.0502` |
| protocol | `0.0812` | `0.0830` | `0.6326` | `0.5558` |

The corresponding 24-step open-loop scores were:

| world | Bayes filter | action-only | history |
| --- | ---: | ---: | ---: |
| relational | `0.3941` | `0.9258` | `1.3923` |
| numeric dynamics | `1.1314` | `2.9419` | `3.6550` |
| protocol | `0.2870` | `0.6326` | `0.8057` |

Within this finite prior, the Bayes filter nearly reaches the state ceiling in
all three worlds and substantially beats both public-history baselines. This
supports the diagnosis that the current failure is an inference/model
representation problem, not an absence of predictable structure. It does
**not** prove that the state is globally identifiable: a 32-state evaluator
prior can be easier than the full world distribution. The next belief-model
experiment must therefore enlarge and vary the prior rather than treat these
numbers as a general-world claim.

The recursive score is obtained by propagating the belief through all possible
transition branches without feeding the model's own predicted observation
back as if it were real evidence. This keeps the filter distinct from the
history model's autoregressive rollout.

## Data-collection diagnostic

The negative random-trace result does not by itself distinguish a weak model
from an uninformative action distribution. A separate evaluator-owned
structured-sequence ablation therefore repeats the comparison without changing
the world or the acceptance rule:

- random actions: history loses to action-only in all three worlds;
- repeated probing sequences: the result changes by mechanics, but the
  default fixed-seed run still does not pass the numeric or protocol gate;
- the relational, numeric, and protocol outcomes remain separate measurements.

This is not a capability win. It is a diagnostic showing that data collection
can change the measured regime, without establishing that the current model
benefits reliably. The probing sequences are evaluator fixtures, not an
autonomous goal generator, and must not be presented as AGI behavior.

Teacher-forced and recursive scores are kept separate. A model can use the
realized previous observation successfully while failing when it feeds its own
prediction back into the next step. The latter is the relevant metric for
long-horizon autonomous use; the former only localizes where a failure occurs.

## Limitations

This first model is a transparent smoothed categorical table, not a learned
neural representation. The public tokenization is hand-defined and the
cross-world test currently includes relational, numeric dynamics, and an
undocumented stateful protocol.
Relative acceptance is implemented separately, but it does not override this
failed action-only gate.