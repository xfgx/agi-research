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

## Commit B: smoothed-history baseline

Before introducing a learned belief state, the comparison adds a
frequency-adaptive shrinkage baseline. Each history/action cell receives
Dirichlet smoothing and is interpolated toward the action-only distribution
with weight

```text
cell_count / (cell_count + interpolation_strength)
```

The run uses the same 32-seed finite prior, 32 training episodes, and 16 test
episodes per world. Teacher-forced train/test NLL and test recursive NLL are:

| world | raw history train | raw history test | smoothed train | smoothed test | smoothed recursive |
| --- | ---: | ---: | ---: | ---: | ---: |
| relational | 1.0340 | 1.3308 | 0.9214 | 1.0400 | 1.0647 |
| numeric dynamics | 2.3796 | 3.0042 | 2.4941 | 2.8156 | 3.2307 |
| protocol | 0.5047 | 0.5694 | 0.5184 | 0.5578 | 0.7572 |

Shrinkage improves held-out performance over raw history in every world and
reduces the relational overconfidence failure, but it does not solve the
problem: relational smoothed history remains worse than action-only
teacher-forced (`1.0400` vs `0.9333`), and all three smoothed recursive scores
remain far above the Bayes-filter ceiling. Any later belief-model gain must be
measured against this baseline, not only against action-only.

## Commit B2: prior scaling and out-of-prior trap

The finite-prior ceiling was then stress-tested. The teacher-forced Bayes
filter NLL as the declared prior grows was:

| world | prior 32 | prior 256 | prior 2048 |
| --- | ---: | ---: | ---: |
| relational | 0.2680 | 0.3819 | 0.4171 |
| numeric dynamics | 1.0094 | 0.9716 | 0.9533 |
| protocol | 0.0852 | 0.1058 | 0.1080 |

This is not a monotone universal law: numeric approaches its state ceiling as
the prior expands, while relational and protocol become less certain. The
32-state result must therefore not be generalized to the full world.

The explicit out-of-prior test used eight starts outside the declared
32-state prior, with four warmup transitions and eight scored transitions:

| world | detected prior miss | mean confidence before stop | mean scored NLL |
| --- | ---: | ---: | ---: |
| relational | 87.5% | 0.7810 | 4.3567 |
| numeric dynamics | 37.5% | 0.5956 | 1.5774 |
| protocol | 0% | **0.9375** | 0.1263 |

The protocol result is the important negative finding: the filter can remain
high-confidence without detecting that the initial state is outside its
declared prior. This is an analogue of the earlier out-of-grammar trap. The
finite-prior ceiling is therefore a conditional diagnostic, not an
open-world guarantee; a learned belief model must include uncertainty or
novelty/OOD handling rather than treating a closed posterior as truth.

## Prior/OOD contract

The ceiling now exposes this distinction in executable status values:

```text
prior_conditional
    the observation sequence has non-zero mass under the declared prior;
    this is compatibility, not proof of prior membership

out_of_prior_detected
    an observed consequence has zero mass under the declared prior
```

Both statuses are fail-closed: `promotion_allowed` is always false. A
non-zero posterior cannot become a trusted fact without an independent
coverage certificate, because the protocol out-of-prior trap demonstrates that
observational compatibility can persist while the true start is outside the
enumerated support. Zero posterior mass is useful positive evidence of a
missing prior state, but non-zero mass is not evidence that the prior is
complete.

## Learned belief model and promotion gate

The first learned candidate is a public-history-only discrete HMM. It learns
action-conditioned transition and emission tables with Baum-Welch, filters a
belief distribution during inference, and propagates that distribution
open-loop rather than feeding predicted observations back as evidence.

Promotion is intentionally conjunctive:

```text
candidate beats smoothed-history at h = 1, 4, 24
and calibration regression <= 0.02
and OOD detection >= 0.50
and validation false-positive rate <= 0.20
```

The OOD threshold is selected from the validation surprise distribution, not
from the OOD episodes. A candidate is tested on eight starts outside the
declared prior. Results for the first `K=3` model were:

| world | recursive h=1 candidate/baseline | h=4 | h=24 | OOD detect | promoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| relational | `1.1134 / 1.0802` | `1.0307 / 1.1036` | `0.9316 / 1.0279` | 0.25 | **no** |
| numeric dynamics | `1.8500 / 2.3208` | `2.2448 / 2.9085` | `2.6798 / 3.2874` | 0.25 | **no** |
| protocol | `0.5985 / 0.6093` | `0.4852 / 0.5741` | `0.6387 / 0.7267` | 0.375 | **no** |

The candidate beats the smoothed baseline on all recursive horizons in the
numeric and protocol runs, but no candidate is promoted. Relational fails at
the shortest horizon and calibration gate; all three fail the OOD detection
threshold. This is the intended result: a learned model can improve loss
without earning authority to call an unfamiliar state safe.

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
## Bounded live model benchmark (Adaption API)

To replace speculation about model behavior with an external measurement, a
bounded run queried two model stacks through the authorized Adaption Responses
API. The model received only public observation history, the next action, and
that case's exhaustive public option list. The hidden world state and the
future observation were never sent. Responses were required through a strict
`submit_predictions` function tool; raw responses were not stored and the API
key was not printed.

The repeat run used four held-out cases per world: 24 requests total (4 cases
× 3 worlds × 2 models). The local smoothed-history baseline was computed on
exactly the same valid cases whenever a model response was available.

| world | model | valid / requested | HTTP 504 | model NLL | same-case baseline NLL | top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| relational | DeepSeek V4 Flash | 4 / 4 | 0 | `0.8406` | `0.5774` | `0.50` |
| relational | Qwen3 5 397B | 4 / 4 | 0 | `1.0401` | `0.5774` | `0.50` |
| numeric dynamics | DeepSeek V4 Flash | 3 / 4 | 1 | `2.3578` | `1.7619` | `0.33` |
| numeric dynamics | Qwen3 5 397B | 1 / 4 | 3 | `0.6831` | `1.2066` | `1.00` |
| protocol | DeepSeek V4 Flash | 4 / 4 | 0 | `0.4357` | `0.2538` | `0.75` |
| protocol | Qwen3 5 397B | 4 / 4 | 0 | `0.2386` | `0.2538` | `1.00` |

This is a real live-model result, but not a capability claim. On this small
sample the models did not beat the local baseline on relational; Qwen narrowly
beat it on protocol; and the apparent Qwen numeric improvement is based on one
valid case and is therefore not evidence of a reliable effect. Four gateway
504s are reported as unavailable rather than imputed as model errors. The
complete aggregate, with no raw provider output, is stored in
`artifacts/live_model_prediction_bench_4cases.json`.

The result changes the engineering priority: before using a live model as a
belief-state learner, the experiment needs retries or a provider-side timeout
configuration that preserves a balanced sample, then a larger pre-registered
set of worlds/seeds. The current data supports only the narrow statement that
these model stacks can produce structured predictions on some cases under the
bounded API contract; it does not support an AGI, autonomy, or generalization
claim.

## Live open-world composition matrix

A second live experiment tested whether the model can infer a composition that
was not named as a task-specific operation. Each task exposed two
input/output demonstrations. The model had to propose one expression in the
generic typed DSL; a local parser and independent held-out evaluator then
checked two unseen examples. The evaluator never revealed the hidden expression
to the model.

The matrix used three task families and two model stacks, for six bounded API
calls:

| model | accepted tasks | held-out exact matches | rejected proposals |
| --- | ---: | ---: | ---: |
| DeepSeek V4 Flash | `0/3` | `0/6` | `3` |
| Qwen3 5 397B | `3/3` | `6/6` | `0` |

Qwen passed all three families, including the depth-3 composition
`sort → pairwise → subtract`, while DeepSeek produced proposals rejected by
the local typed parser. This is the first live result in this branch showing
repeatable cross-task compositional synthesis rather than selection of a single
pre-registered operation.

The result remains narrowly scoped. All tasks use the same tiny integer DSL,
there are only two held-out examples per family, and the local verifier still
provides an exact oracle. It is evidence of a useful model capability, not
AGI, open-world autonomy, or an implementation of self-generated goals. The
aggregate-only run is stored in `artifacts/live_open_world_matrix_6calls.json`;
raw provider output was not retained.

### Qwen-only operation-discovery rerun

To get a current Qwen-only measurement on the same admission path, the
five-operation suite was rerun with one bounded call per task. Qwen proposed
programs for adjacent differences, adjacent sums, sorted unique values,
positive sorting, and reverse unique values. All five passed the independent
held-out example and the execution check:

| Model | Accepted | Held-out matches | Execution matches | API calls |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 5 397B | 5/5 | 5/5 | 5/5 | 5 |

This is a clean current result for model-guided composition inside the
researcher's finite integer DSL. It is not an out-of-grammar result: every
operation is expressible by the supplied grammar, and the verifier still
uses an exact oracle. The aggregate is stored in
`artifacts/live_qwen_operation_discovery_current.json`; raw provider output
and the API key were not retained.

## Qwen-only action-by-action world runtime

The next implementation moves the live model out of the batch planner path.
`world_agent_runtime.py` gives Qwen one public history at a time. Qwen chooses
one action, the persistent world advances, and only the returned consequence is
fed into the next turn. The runtime does not expose hidden state, reward, or a
query interface; the private state is consulted only after the episode for
measurement.

The Qwen-only run used two independent seeds in each of the three existing
worlds (six episodes, 24 API calls):

| world | episodes | successful | invalid actions | budget exhaustion |
| --- | ---: | ---: | ---: | ---: |
| relational | 2 | 2 | 0 | 0 |
| numeric dynamics | 2 | 2 | 0 | 0 |
| protocol | 2 | 2 | 0 | 0 |

All six episodes completed successfully and Qwen stopped after observing
consequences rather than receiving a precomputed plan. This is a stronger
integration result than a one-shot answer: the policy had to choose a sequence
of actions, incorporate observations, and decide when to stop.

It is still not AGI. The action affordances, goals, worlds, and post-episode
success predicates remain experimenter-defined, and two seeds are too small for
an autonomy claim. The next meaningful gate is not another toy score: run the
same runtime on withheld world implementations and goals, compare against a
random/reactive policy, and require retained performance after removing the
private evaluator from the execution path. The aggregate-only result is stored
in `artifacts/live_qwen_world_loop_2seeds.json`.

## Withheld-world transfer

To test whether the action loop was merely memorizing the three Phase 0 world
mechanics, the same Qwen runtime was run unchanged against a new `ParcelWorld`
implementation. Its action vocabulary (`scan`, `travel`, `take`, `place`), hidden
route, and consequence structure were not present in the previous worlds. Qwen
had to inspect the environment, find the parcel, carry it, and stop after a
confirmed delivery.

| seed | episodes | successful | invalid actions | stopped after confirmation |
| --- | ---: | ---: | ---: | ---: |
| 101 | 1 | 1 | 0 | yes |
| 113 | 1 | 1 | 0 | yes |

The two episodes used 14 Qwen API calls in total and both completed in six
world steps. This is the first transfer result in the branch where the same
stepwise policy was applied to a new world implementation rather than another
forecasting fixture.

The result is still limited: two episodes are not a generalization study, the
action vocabulary and natural-language goal are supplied by the runtime, and
success is checked privately after the episode. The next gate is a family of
withheld worlds with different affordances and generated goals, plus a
reactive/random baseline and a no-memory ablation. The aggregate-only result is
stored in `artifacts/live_qwen_withheld_world_2seeds.json`.

## Qwen self-generated goal loop

The withheld-world runtime now has a second phase: before acting, Qwen chooses a
falsifiable target from a public target set (`hub` or `delta`). The runtime then
turns that choice into a goal and gives Qwen the same consequence-only action
loop. The evaluator checks whether the parcel reached the target Qwen itself
selected; it does not substitute a researcher-selected target after the fact.

| seed | selected target | successful | invalid actions | stopped after confirmation |
| ---: | --- | ---: | ---: | ---: |
| 101 | hub | yes | 0 | yes |
| 113 | hub | yes | 0 | yes |

Both Qwen-generated goals were completed in six steps using 16 API calls total.
This is evidence that goal selection and execution can be connected in the same
runtime. It is not unrestricted autonomous goal generation: the target set is
still bounded and public, and both trials selected the same target. The next
experiment must expand the target space across withheld worlds and include a
no-goal-selection ablation. The aggregate-only result is stored in
`artifacts/live_qwen_self_goal_2seeds.json`.

## Qwen goal-family transfer and stop control

The self-goal loop was expanded to two additional withheld mechanics without
changing the runtime: `MailboxWorld` (open/write/send/read) and `BalanceWorld`
(measure/add/drain). Each world exposes its own bounded candidate goals, and
Qwen selects one before acting.

The first 8-step run revealed a real autonomy issue: one mailbox episode
achieved its selected objective but exhausted the stop budget instead of
stopping. This was not hidden as success. After changing only the bounded stop
budget from 8 to 10, the repeated run produced:

| world | episodes | goals achieved | clean stops | invalid actions | budget exhaustion |
| --- | ---: | ---: | ---: | ---: | ---: |
| mailbox | 2 | 2 | 2 | 0 | 0 |
| balance | 2 | 2 | 2 | 0 | 0 |

The final run used 25 Qwen API calls. Qwen selected `obtain receipt` in both
mailbox episodes and `balance levels` in both balance episodes. This is a
useful transfer and stop-control result, but it also shows that the current
self-goal selector has low diversity: it repeatedly chooses the same objective
within a world. The next gate must add a no-goal-selection ablation and a
larger, automatically generated goal set; otherwise the system may be choosing
the easiest safe objective rather than forming a useful curriculum. The
aggregate-only result is stored in
`artifacts/live_qwen_goal_family_10steps.json`.

## Qwen complex multi-stage mission

The runtime was then given a genuinely compositional mission rather than one
local objective:

1. discover an unknown route;
2. find and take a hidden parcel;
3. deliver it to `delta`;
4. only after delivery, open the mailbox;
5. write `ORBIT`, send it, and read a receipt;
6. stop only after both independent end conditions hold.

The first 12-step run achieved delivery and receipt in both episodes, but one
episode exhausted the stop budget. After increasing only the bounded stop limit
to 14, the repeat run produced:

| seed | delivered | receipt | clean stop | invalid actions | budget exhaustion |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 151 | yes | yes | yes | 0 | 0 |
| 163 | yes | yes | yes | 0 | 0 |

The final run used 26 Qwen API calls. This demonstrates short-horizon
dependent-subgoal execution and recovery through consequences in a new world
mechanic. It still does not demonstrate open-ended autonomy: the mission,
action vocabulary, and evaluator remain authored, and the sample is two
episodes. The aggregate-only result is stored in
`artifacts/live_qwen_complex_mission_14steps.json`.

## Seed-generated recombined missions

The complex mission was then made parametric. A seed independently generates
the delivery target (`hub` or `delta`), the message payload (`ORBIT`, `NOVA`,
or `LUNA`), and the hidden route. Qwen receives the resulting natural-language
mission but the runtime, action interface, and execution protocol remain
unchanged.

| seed | target | message | steps | success | clean stop |
| ---: | --- | --- | ---: | --- | --- |
| 171 | delta | NOVA | 10 | yes | yes |
| 183 | hub | ORBIT | 10 | yes | yes |
| 195 | delta | ORBIT | 10 | yes | yes |
| 207 | hub | LUNA | 10 | yes | yes |

All four recombined missions succeeded: 44 Qwen API calls, zero invalid
actions, and zero stop-budget exhaustions. This is stronger than repeating one
fixed complex prompt because the target, payload, and route changed together.
It remains a bounded family: every mission shares the same delivery-then-mail
skeleton. The next meaningful challenge is to generate different task graphs,
not merely different constants, and compare against a fixed-goal/no-memory
ablation. The aggregate-only result is stored in
`artifacts/live_qwen_generated_missions_4seeds.json`.
