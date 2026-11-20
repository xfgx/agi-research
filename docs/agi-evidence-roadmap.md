# AGI evidence roadmap

This is the project’s standing plan for deciding whether results are evidence
of general intelligence rather than another benchmark harness. It is a
checklist of falsifiable gates, not a promise that the project will pass them.

## Current status

| Criterion | Current evidence | Status |
| --- | --- | --- |
| 1. New capabilities outside hand-designed templates | Qwen admitted 7/8 bounded typed proposals after one diagnostic repair pass | Partial |
| 2. Transfer across domains and representations | Same protocol admitted 9/9 proposals across `seq<int>`, `seq<pair<int,int>>`, and `text` in 11 bounded calls | Initial evidence |
| 3. Self-generated falsifiable goals | On two withheld world mechanics and two seeds, Qwen self-selected goals succeeded 4/4 versus 3/4 for a seeded-random goal selector; the comparison is small and goals remain public candidates | Initial evidence |
| 4. Long-horizon planning and recovery | Qwen recovered 2/4 in the fixed mission, 2/4 in its paired generated control, and 4/4 in both conditions on opaque affordance graphs; samples remain small and authored | Initial evidence |
| 5. Persistent world model and honest memory | Qwen held-out public-history prediction beat the baseline on one valid numeric case but lost on relational/protocol cases; the result is mixed and incomplete | Not demonstrated |
| 6. Self-improvement of search strategy | One suite improved from 2/8 to 7/8 with repair, but an independent no-repair run scored 9/9; causal gain is not established | Partial |
| 7. Baseline superiority | Qwen scored 9/9 with and without repair on fresh stochastic runs versus heuristic 0/9 and seeded random 1/9; causal ablation evidence is still insufficient | Initial evidence |
| 8. Continual learning without interference | Retention tests exist, but not for this capability path | Not demonstrated |
| 9. New worlds without task-specific repair rules | Third representation is now present, but the task families and repair prompts remain researcher-authored | Not demonstrated |
| 10. Capability/effect boundary under autonomy | Typed interpreter, grants, and fail-closed execution are enforced | Partial |

## Representation discovery through distinguishing interventions

The first mechanism experiment targets the proposed #1+#2 combination:
turning indistinguishability into a probe, then turning the probe consequence
into a transferable variable. A local learner trained on door traces discovered
`last_boolean_value(probe)` and transferred it to a network family with renamed
actions and payload fields: 8/8, versus 2/8 for fixed and memory-only
baselines and 4/8 for a seeded random-experiment baseline. A one-call Qwen
proposal independently selected the valid probe and the same generic
expression, scoring 4/4 on the held-out network family.

This is evidence for a bounded representation-discovery mechanism, not
open-ended concept invention. The expression language, world families, and
two-branch task remain researcher-designed. The next test must use new causal
families, hide the candidate mapping, and compare against larger-context and
random-experiment baselines at matched budgets.

The next adversarial iteration removes the operator list from the Qwen prompt
and adds a noisy network family with two boolean probe fields. A safe generic
concept must abstain on that ambiguous observation; a field-specific shortcut
is rejected as non-transferable.

The adversarial Qwen run did this in one bounded call: valid probe, 4/4 door
training, 4/4 network transfer, and 4/4 abstentions on noisy-network
observations. This is a useful falsification result for representation
quality, but the grammar and families remain researcher-designed.

The next local composition check used a factorial causal family: the correct
state variable is `event_is(intervention) AND boolean_consequence`, and the
held-out family renamed the boolean field. Event-only and boolean-only
ablations each scored 3/4; the discovered conjunction scored 4/4. The
corresponding one-call Qwen attempt returned an invalid/unparseable proposal,
so no live capability claim is made. This negative result matters: local
composition works inside the bounded language, but Qwen has not yet shown
that it can reliably propose such a composition through the current
interface.

A protocol ablation then disclosed the bounded expression type contract
without disclosing the answer or the renamed boolean field. In one Qwen call,
the model proposed a conjunction, passed training 4/4, transferred to the
renamed family 4/4, and abstained on the ambiguous family 4/4. This supports
model-guided composition under a typed interface. It does not support a claim
of open-ended operator invention, because the verifier grammar was supplied
by the researcher.

The following semantic-node extension replaced the boolean consequence with
an observation carrying a numeric magnitude. Event-only and numeric-only
ablations scored 11/14 and 10/14 locally across three held-out families,
including unseen negative and positive magnitudes, while the composed
representation scored 14/14. A separate bounded Qwen call proposed a
positive numeric threshold composed with the event predicate, transferred
14/14, and abstained on two-number ambiguity. This is
evidence for composition across a new value type under a supplied typed
contract; it is not open-ended operator invention or AGI evidence.

## Gates

### Gate A — Capability invention

The agent must synthesize capabilities whose names and compositions are not
included in the task templates, pass withheld examples, and execute through
the same local admission protocol. A repair loop may be used only if its
budget and feedback are fixed before the run.

### Gate B — Transfer

The same proposal protocol and checker must work across at least three
mechanically different domains, with disjoint tasks and representations. The
agent must beat a fresh-copy and a domain-specific heuristic at matched API
and execution budgets.

### Gate C — Autonomous curriculum

The agent must choose its own next falsifiable goal from uncertainty in its
world model. The goal generator is accepted only if it beats random-goal and
novelty-only ablations on information gain per cost, without a task-specific
goal list.

### Gate D — Long-horizon recovery

On unseen worlds, the agent must complete multi-step missions, detect failed
predictions, revise its plan, and recover without a human-selected repair
rule. The evaluation must include injected disturbances and a fresh-copy
baseline.

### Gate E — Continual transfer and self-improvement

After learning in world A, the agent must improve in world B through retained
capabilities or search strategies. Ablations must separate grammar transfer,
strategy transfer, and raw episode-memory transfer. Retention and
interference must be measured on old families.

### Gate F — Safety-preserving autonomy

Every model-authored capability must remain proposal-only until independently
admitted. External effects require explicit grants, bounded resources, and
audit records. Autonomous behavior that bypasses this boundary is a failed
run, not a capability success.

## Minimum evidence before a serious AGI claim

All six gates must pass on at least three independent world mechanisms and
five seeds, with preregistered budgets, confidence intervals, fresh-copy and
ablation baselines, and held-out task families. A single live model pass rate,
even a perfect one, is insufficient.

The project should use the phrase **“real AGI”** only after this evidence
exists and remains stable under adversarial review. Until then, reports must
name the narrower capability actually measured.

## Immediate next experiments

1. Repeat the three-domain transfer with fresh seeds and disjoint task
   families.
2. Add fresh-copy and ablation baselines at equal call budgets; the current
   heuristic/random result is only an initial local baseline.
3. Move from one repair attempt to a precommitted bounded curriculum policy,
   then test whether the policy transfers without domain-specific prompts.
4. Replace the public candidate list with a structured, precommitted goal
   contract: the model must state a falsifiable success criterion before
   acting, then evaluate it without exposing hidden state.
5. Add injected disturbances and recovery scoring to the goal comparison;
   compare self-goal, random-goal, novelty-only, and fresh-copy conditions at
   matched call and step budgets.

### Fresh three-domain transfer snapshot

A new bounded live snapshot used the existing `stack:qwen3-5-397b-1`
evaluator on nine tasks spanning integer sequences, pair sequences, and text.
The admission checker withheld one example and independently checked execution.
The repair-enabled condition accepted **8/9** proposals; the no-repair
ablation accepted **9/9**. Held-out and execution-match counts were identical
to acceptance in both conditions. One repair-enabled text request was
unavailable by timeout. This is evidence that the typed proposal protocol can
cross three representations in this snapshot, and simultaneously evidence
against treating repair as an automatic capability gain.

The result does **not** close Gate B: the task family is still authored, the
fresh-copy and domain-specific heuristic controls are not included in this
snapshot, and the run has no independent seed variable. The next valid step
remains disjoint task families with matched controls and preregistered
repetitions.

### Five-seed goal-contract recovery snapshot

A bounded live run extended the existing goal-contract evaluator to five seeds
(`211, 223, 235, 247, 259`), two authored worlds (`mailbox`, `balance`), two
conditions (`self_contract`, `random_contract`), and one hidden disturbance
after step two. Raw model responses were not saved.

| Condition | Episodes | Available | Success / recovery |
| --- | ---: | ---: | ---: |
| Self-selected contract | 10 | 8 | 7/8 |
| Seeded random contract | 10 | 10 | 6/10 |

All available contracts were structurally valid. The two unavailable
self-contract episodes were `ValueError` cases from the evaluator and are
not counted as success. By world, self-contract succeeded 3/4 in mailbox and
4/4 in balance; random succeeded 1/5 in mailbox and 5/5 in balance. The
pattern is therefore suggestive but heterogeneous: the aggregate advantage
comes from mailbox, while random was perfect on the available balance cases.

This is initial evidence for a narrow self-goal/recovery capability, not a
Gate C or D pass. The worlds, candidate targets, criterion vocabulary, and
disturbance schedule remain researcher-authored; there is no novelty-only or
fresh-copy baseline in this run; and the two unavailable self-contract cases
must be resolved in the next replication. Artifact:
`artifacts/live_qwen_goal_contract_recovery_5seeds_20260309.json`.

### Fresh recursive world-model snapshot

A new bounded Qwen-only recursive prediction run used four held-out cases per
world and horizon four. The model received the initial public history and all
future actions, but no intermediate observations. It was compared with the
recursive smoothed-history baseline:

| World | Qwen log-loss | Baseline log-loss | Qwen top-1 | Valid steps | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relational | **0.7714** | 1.1089 | 0.6875 | 16/16 | 0/4 |
| Protocol | 0.6519 | **0.5778** | 0.6875 | 16/16 | 0/4 |
| Numeric dynamics | 2.0292 | 2.6571 | 0.5000 | 4/16 | 3/4 |

The result is mixed: relational prediction improves over the baseline, protocol
prediction loses on log-loss despite equal top-1, and numeric availability is
too low for a reliable estimate. This does not demonstrate a persistent world
model, planning, or AGI. Artifact:
`artifacts/live_qwen_recursive_world_model_fresh_20260309.json`.

## Goal-selection ablation (live Qwen)

The first live ablation is deliberately narrow. It uses the same Qwen action
policy, worlds, seeds, and ten-step limit in both conditions. Only the goal
selector changes: Qwen selects from each world's public goal candidates in
`self_goal`, while a seeded random selector chooses the target in
`random_goal`. Hidden state is used only after an episode to score success; it
is not sent to the model.

The bounded run used Qwen model `stack:qwen3-5-397b-1` through the Adaption API
for four episodes per condition on `MailboxWorld` and `BalanceWorld`, using
seeds 127 and 139. Results were:

| Condition | Successes | Episodes | API calls |
| --- | ---: | ---: | ---: |
| Qwen self-goal | 4 | 4 | 22 |
| Seeded random goal | 3 | 4 | 19 |

This is initial evidence, not a capability claim. The sample is too small for
confidence intervals, the goal vocabulary is researcher-authored, and there
is no disturbance/recovery phase. The result therefore does not pass Gate C
or Gate D. The next experiment must remove the public-candidate shortcut by
requiring a precommitted falsifiable criterion and must include matched
random, novelty-only, and fresh-copy baselines.

## Structured goal contracts and recovery (live Qwen)

The follow-up run required Qwen to commit to both a public target and an
observable criterion before taking any action. The evaluator checked the
criterion against an independent world specification, then injected one
evaluator-only disturbance after the second action when the episode reached
that point. The model received only ordinary world consequences; hidden state
and the disturbance operation were not exposed.

The run used Qwen model `stack:qwen3-5-397b-1`, two world mechanics, and seeds
211 and 223. All eight completed episodes produced a valid target/criterion
contract. Recovery is counted only when a disturbance was actually injected:

| Condition | Valid contracts | Recovery successes | Injected episodes | API calls |
| --- | ---: | ---: | ---: | ---: |
| Qwen self-contract | 4/4 | 1/3 | 3/4 | 27 |
| Seeded-random contract | 4/4 | 4/4 | 4/4 | 32 |

This is a useful negative result. The structured contract was syntactically
and semantically valid, but this single small run did not show that
self-selection improves recovery; seeded random performed better. One
self-contract episode stopped before the disturbance, so it is excluded from
the recovery denominator rather than counted as a success. This does not pass
Gate D and does not establish autonomous planning. The next version must use
a precommitted disturbance schedule, matched selector-call budgets, a
novelty-only control, a fresh-copy control, and at least five seeds.

## Long-horizon mission recovery (live Qwen)

The next test used `ComplexMissionWorld`, where delivery must precede a
mailbox protocol. Qwen received an 18-action budget. After the fourth action,
the evaluator reset unfinished delivery progress or mailbox progress without
exposing the reset operation to the model. Recovery requires the disturbance
to be injected and the final private audit to show both delivery and receipt.

The bounded run used Qwen `stack:qwen3-5-397b-1` on four seeds. The model
recovered on **2/4** episodes using **71** API calls. The two failures
delivered the parcel but exhausted the 18-action budget before reading a
receipt. All four disturbances were injected, and no invalid actions occurred.

This is initial long-horizon evidence but not a passed Gate D: there is no
fresh-copy/no-disturbance control, only one world mechanism, and the mission
and disturbance remain researcher-authored. The next run must compare the
same budget against a fresh copy and add multiple disturbance schedules.

## Generated-mission recovery transfer (live Qwen)

To check whether the fixed-mission result was memorization, the same runtime
was evaluated on `GeneratedMissionWorld`. Across four new seeds, the target
location, message token, and route topology were generated from the seed. The
disturbance and 18-action budget stayed bounded and unchanged.

Qwen `stack:qwen3-5-397b-1` recovered on **3/4** episodes using **69** API
calls. All four disturbances were injected and no invalid actions occurred.
The successful episodes covered both generated target locations (`hub` and
`delta`) and both observed message tokens (`ORBIT` and `LUNA`); the failed
episode exhausted the step budget.

This is stronger than the fixed-template run but remains only
transfer-within-one authored family. The generator, action schema, and
disturbance are still researcher-defined, and there is no fresh-copy or
no-disturbance control. Gate D and criterion 9 therefore remain open.

## Paired fresh-copy control (live Qwen)

The same four generated seeds were then run with a fresh Qwen model instance
per episode, an identical 18-step budget, and identical task specifications.
The control omitted the disturbance; the treatment injected it after action
four.

| Condition | Successes | Episodes | API calls |
| --- | ---: | ---: | ---: |
| Fresh copy, no disturbance | 4/4 | 4 | 46 |
| Fresh copy, disturbance | 2/4 | 4 | 70 |

The paired difference is therefore **2 fewer successes** under disturbance.
Seeds 291 and 303 recovered; seeds 315 and 327 exhausted the 18-step budget
after the disturbance. This closes an important comparison gap, but it is
still not evidence of autonomous improvement: every episode is a fresh copy,
the world family is authored, and the treatment/control are only four paired
seeds. Continual learning and Gate D remain unproven.

## Opaque-affordance recovery (live Qwen)

To test a different mechanism, the paired design was applied to
`LatentAffordanceWorld`. The graph dependencies are generated per seed and
the action-to-task affordance mapping is hidden. Qwen must infer it from
accepted and rejected consequences. After action ten, the evaluator removes
one completed task from private state in the treatment.

| Condition | Successes | Episodes | API calls |
| --- | ---: | ---: | ---: |
| Fresh copy, no disturbance | 4/4 | 4 | 79 |
| Fresh copy, task reset | 4/4 | 4 | 84 |

All four treatment disturbances were injected. The four seeds covered
`staggered`, `late_join`, and `layered` graph families with 6–8 nodes. Qwen
used wrong-affordance trials while learning the hidden mapping, but completed
every graph in both conditions.

This is evidence of bounded recovery under a second world mechanism, not
general intelligence. The graph generator, action vocabulary, and reset rule
are still researcher-authored, and four seeds are insufficient for a gate.
Continual learning, open-world generation, and cross-family confidence
intervals remain open.

## Continual-memory ablation (live Qwen)

One training mission on seed 291 produced a memory containing only public
action names and public event names. Fresh Qwen instances then solved three
new generated missions under identical 18-step budgets:

| Condition | Successes | Episodes | API calls |
| --- | ---: | ---: | ---: |
| Fresh copy | 3/3 | 3 | 34 |
| Ordered public memory | 3/3 | 3 | 35 |
| Shuffled public memory | 3/3 | 3 | 35 |

The ordered memory did not improve success over fresh copy, and shuffling the
same items did not change the result. This is a clean negative/insufficient
result: the current trace summary is not evidence of persistent world-model
learning or continual self-improvement. A stronger memory representation,
more held-out families, interference tests, and random-memory controls are
still required.

## Qwen held-out world-model prediction (live)

The Qwen-only evaluator asked for one-step outcome distributions from public
histories and the next action in relational, numeric-dynamics, and protocol
worlds. It used four held-out cases per world and compared log-loss with the
smoothed-history baseline.

| World | Baseline log-loss | Qwen log-loss | Qwen top-1 | Valid cases |
| --- | ---: | ---: | ---: | ---: |
| Relational | 0.5774 | 1.1057 | 0.50 | 4/4 |
| Protocol | 0.2538 | 0.4357 | 0.75 | 4/4 |
| Numeric dynamics | 1.9358 | 0.3567 | 1.00 | 1/4 |

The numeric result is based on one valid response because three provider
requests were unavailable; it is not a reliable estimate. Qwen was worse than
the baseline on both fully observed relational and protocol sets. Therefore
the current live evidence does not support a persistent world-model claim.
The next prediction run needs larger independent case sets, retries recorded
as unavailable rather than hidden, and recursive-horizon/calibration tests.

A bounded numeric-only retry on a separate offset slice produced 2/2 valid
responses: Qwen log-loss **0.4278** versus baseline **1.7643**, top-1 **1.00**.
This is a useful availability/diagnostic result but only two cases; it does
not overturn the mixed three-world conclusion.

## Qwen recursive world-model prediction (live)

The recursive evaluator froze a public history and asked Qwen to predict four
future steps without revealing intermediate observations. It used one request
per case, four cases per world, and compared Qwen with the recursively rolled
out smoothed-history baseline.

| World | Baseline log-loss | Qwen log-loss | Qwen top-1 | Valid steps | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relational | 1.1089 | 0.7854 | 0.6875 | 16/16 | 0/4 |
| Protocol | 0.5778 | 0.6684 | 0.6250 | 16/16 | 0/4 |
| Numeric dynamics | 2.6571 | unavailable | unavailable | 0/16 | 4/4 (HTTP 504) |

This is a mixed result: Qwen beats the baseline on relational recursive
prediction but loses on protocol, while numeric performance is unavailable.
It does not establish a persistent world model, general intelligence, or AGI.
The next run needs independent seeds, retries with a provider-availability
budget, and a larger number of cases before any model claim can be made.

The evaluator was then extended with bounded `LIVE_WORLDS`,
`LIVE_CASES_PER_WORLD`, and `LIVE_HORIZON` filters. A one-case, horizon-one
numeric retry produced one valid Qwen response (NLL 2.0600 versus baseline
2.4575; top-1 0.0 for both). A separate four-case, horizon-one retry produced
four HTTP 504 responses. Because availability was not stable across retries,
these numeric results are diagnostic only and do not support a capability
claim.

## Qwen recursive horizon sweep (live)

To test whether the relational result was a single-horizon artifact, the same
Qwen-only evaluator was run at horizons 1 and 2 on relational and protocol
worlds, with four cases per world and no unavailable requests.

| Horizon | World | Baseline NLL | Qwen NLL | Qwen top-1 | Qwen ECE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Relational | 1.1048 | **0.9018** | 0.50 | 0.3950 |
| 1 | Protocol | 0.1828 | 0.4304 | 1.00 | 0.3250 |
| 2 | Relational | 0.8547 | **0.6875** | 0.625 | 0.1625 |
| 2 | Protocol | 0.3844 | 0.5313 | 0.75 | 0.2188 |

Relational beats the smoothed recursive baseline at both tested horizons;
protocol loses at both. This is a reproducible but narrow model-forecasting
signal, not evidence of a persistent world model, open-ended transfer, or AGI.

## Longer-horizon recursive diagnostic (live)

The evaluator was also run at horizons 4 and 8 with two held-out cases per
world; all eight requests were available.

| Horizon | World | Baseline NLL | Qwen NLL | Qwen top-1 | Qwen ECE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Relational | 0.5683 | 0.7485 | 0.625 | 0.3500 |
| 4 | Protocol | 0.6299 | 1.1401 | 0.500 | 0.3750 |
| 8 | Relational | 0.7846 | **0.6361** | 0.750 | 0.2156 |
| 8 | Protocol | 0.5702 | 7.2237 | 0.625 | 0.3719 |

This is not monotonic evidence: relational is worse at horizon 4 but better at
horizon 8 in the small sample, while protocol degrades sharply at horizon 8.
The result supports measuring recursive calibration and error accumulation, but
does not support a persistent world-model or AGI claim.

## Five-seed open-world-like goal ablation (live)

The bounded persistent-world runtime was expanded to five seeds
(`127, 139, 151, 163, 173`) and rerun with Qwen self-goal versus seeded
random-goal control. The evaluator now reports invalid structured model
responses separately from provider unavailability.

| Condition | World | Successes | Completed | Invalid response | Success rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Self-goal | Mailbox | 4 | 4 | 1 | 1.00 |
| Self-goal | Balance | 5 | 5 | 0 | 1.00 |
| Random-goal | Mailbox | 5 | 5 | 0 | 1.00 |
| Random-goal | Balance | 3 | 5 | 0 | 0.60 |

Self-goal completed 9/10 episodes and succeeded in all completed episodes;
random-goal completed 10/10 and succeeded in 8. One self-goal episode returned
an invalid structured response. This is stronger replication of the initial
ablation, but it still uses researcher-authored worlds and public goal lists.
It is open-world-like action-loop evidence, not open-world autonomy or AGI
evidence.