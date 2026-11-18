# Cross-domain general optimization evaluation

## Contract

This experiment uses one Qwen protocol across three different optimization
semantics:

1. 0/1 knapsack;
2. weighted interval scheduling;
3. maximum independent set.

Every instance has eight binary decisions. The model receives the instance
description but not the exact optimum. The local evaluator checks feasibility,
computes the exact optimum by exhaustive enumeration, and accepts only an
optimal certificate. It also records a simple heuristic score and the exact
probability that a uniformly random bit vector is optimal.

The live run uses two independent seeds per domain. Raw responses and API keys
are not stored.

## Live result

The first six-call run produced no parseable certificates. A repeat with the
same tasks and a larger bounded output budget produced one accepted result:

| Domain | Seeds | Accepted | Notes |
| --- | ---: | ---: | --- |
| knapsack | 2 | 0 | no parseable certificates |
| interval scheduling | 2 | 1 | seed 5202, exact optimum 53 |
| independent set | 2 | 0 | no parseable certificates |

Aggregate: `artifacts/live_qwen_general_optimization_v2.json`.

The accepted interval-scheduling instance had:

- exact optimum: `53`;
- heuristic score: `46`;
- random-optimal probability: `0.390625%`;
- Qwen certificate: accepted by the exact verifier;
- API calls: `2` including one bounded retry.

Overall acceptance was **1/6**. This is a real cross-domain optimization
signal, but it is weak and uneven: two domains produced no certificate, and
one domain produced one accepted instance. It does not establish general
optimization, autonomous goal formation, or AGI.

## Required next evidence

A stronger claim would require more seeds, a fixed budget across domains,
comparison against heuristic and random controls, and successful transfer to
unseen optimization semantics without task-specific repairs.

## Unseen max-cut semantics

The next transfer control adds maximum cut as a fourth domain. A bit vector
partitions vertices into two sides; the objective is the number of crossing
edges. It uses the same six-bit certificate protocol, exact enumeration, and
heuristic/random accounting, without exposing the optimum to Qwen.

## Six-decision difficulty control

The same three domains were rerun with six binary decisions instead of eight;
the exact verifier and generic certificate protocol were unchanged.

| Domain | Accepted | Exact optimum scores | Heuristic scores |
| --- | ---: | --- | --- |
| knapsack | 1/2 | `32, 0` | `29, 48` |
| interval scheduling | 1/2 | `17, infeasible` | `14, 37` |
| independent set | 2/2 | `4, 4` | `3, 2` |

Overall acceptance rose to **4/6**. Accepted candidates were exact, and the
independent-set domain reached 2/2. Random-optimal probabilities were
1.5625% for the six-item knapsack and independent-set instances, and 1.5625%
or 3.125% for the scheduling instances. Aggregate:
`artifacts/live_qwen_general_optimization_size6.json`.

This is stronger evidence for bounded cross-domain optimization at a small
finite scale than the 8-decision run, but it is still not general
optimization: two of six instances failed, the domains and generators are
hand-designed, and no autonomous goal selection or open-world transfer has
been shown.

## Unseen max-cut transfer result

The max-cut control used the same six-bit protocol but a fourth optimization
semantics. On the combined eight-instance run:

| Domain | Accepted | Exact score / heuristic score |
| --- | ---: | --- |
| knapsack | 2/2 | `32/29`, `48/48` |
| interval scheduling | 1/2 | `17/14`, one invalid response |
| independent set | 2/2 | `4/3`, `4/2` |
| max-cut (unseen) | 1/2 | `4/4`, one invalid response |

Overall acceptance was **6/8**. The max-cut domain produced one exact
certificate and one invalid model response. Its exact random-optimal
probabilities were 6.25% and 12.5%; these are controls, not model scores.
Aggregate: `artifacts/live_qwen_general_optimization_with_maxcut.json`.

This is evidence that the same certificate path can transfer to one new
optimization semantics at a small finite scale. It is not yet general
optimization: coverage is incomplete, the instances are hand-generated, and
no self-generated objective or open-world domain transfer has been tested.

## Corrected set-cover run

The first set-cover integration exposed a verifier bug: `_best_binary`
initialized the best score to `-1`, which is invalid for the negative score
used to encode minimization. Those two set-cover rows are excluded from all
claims. The initializer was corrected to a true lower bound and set-cover was
rerun in isolation.

| Seed | Exact selected-set minimum | Qwen |
| ---: | ---: | --- |
| 5501 | 3 | accepted |
| 5502 | 2 | accepted |

The corrected result is **2/2**. Random-optimal probabilities were 10.9375%
and 4.6875%; the heuristic matched the optimum on both instances. Aggregate:
`artifacts/live_qwen_general_optimization_setcover_fixed.json`.

With the corrected set-cover run added to the valid 8-instance max-cut
aggregate, the current combined evidence is **8/10** accepted certificates.
This is still bounded evidence: one verifier defect was found and fixed, and
the domain families remain researcher-defined.

## Unseen set-cover objective

The next control adds set cover, where feasibility requires covering an
eight-element universe and the optimization direction is reversed: minimize
the number of selected sets. The generic certificate remains a six-bit
vector; the exact verifier compares the negative set count to the optimum.

## Additional held-out semantics

Two further domains were added without changing the six-bit certificate
format or the exact verifier:

- `maximum_coverage`: select at most three sets and maximize the number of
  covered universe elements;
- `balanced_partition`: split weighted items into two sides and minimize the
  absolute difference between side totals, encoded as a maximized negative
  score.

Qwen was run live on two seeds per domain:

| Domain | Accepted | Heuristic exact |
| --- | ---: | ---: |
| maximum coverage | 2/2 | 2/2 |
| balanced partition | 1/2 | 2/2 |

The balanced-partition failure was an invalid model response after one
bounded retry, not an incorrect certificate. The exact verifier therefore
still treats it as a failure; a missing certificate is not silently converted
into success.

The conservative aggregate of the valid 14 rows is **11/14** accepted Qwen
certificates versus **9/14** instances where the local heuristic happened to
reach the exact optimum. The per-domain breakdown and source-artifact list
are generated by `evals/summarize_general_optimization.py` and recorded in
`artifacts/live_qwen_general_optimization_aggregate.json`.

This is a broader finite optimization result, not evidence of general
intelligence. The tasks remain researcher-generated, six decisions keep exact
verification cheap, and the new domains were described explicitly in the
prompt. No autonomous objective formation, open-world action, or transfer
outside the supplied task representation has been demonstrated.

## Bounded meta-objective selection

The next experiment tests a stronger but still narrow capability: Qwen sees a
portfolio containing one coverage, one partition, and one cut problem, then
must choose a task and submit its six-bit certificate. The outer utility is
explicitly `benefit * normalized_inner_quality - cost`. The local verifier
enumerates every task/vector pair and accepts only a globally optimal utility;
ties are allowed by utility, so the verifier does not require one arbitrary
bit pattern.

Controls are a generic one-bit coordinate-ascent heuristic and a deterministic
random feasible choice. On three live Qwen episodes:

| Measure | Result |
| --- | ---: |
| Qwen globally optimal joint certificates | 1/3 |
| heuristic joint optimum | 1/3 |
| random control joint optimum | 0/3 |

The first bounded run produced no parseable `(task_id, bits)` pair. A strict
fallback parser was added for the already-visible task identifiers and
six-bit vector, then the same three-episode run was repeated. The fallback
does not weaken acceptance: the exact local utility verifier remains
authoritative. Aggregate:
`artifacts/live_qwen_meta_objective_selection_fallback.json`.

This is a small positive result for joint task-selection and optimization
under an explicit utility, not autonomous goal formation. The portfolio,
utility weights, and task semantics are researcher-defined; Qwen did not
invent the objective or act in an open world. The result is therefore a
candidate mechanism requiring larger held-out portfolios and independent
utility generation, not an AGI claim.

## Information-gain selection: negative result

To test whether the outer loop could choose an informative experiment rather
than merely optimize a supplied task, a separate Qwen-only run exposed a
finite prior over five hidden mechanisms and four binary probes. Each probe
had a cost and a deterministic outcome for each hidden mechanism. The exact
local verifier computed expected entropy reduction per cost.

Qwen selected `probe_alpha` in all four episodes and reached **0/4** exact
information-gain choices. The simple partition-count-per-cost heuristic
reached **4/4**, while the deterministic random control reached **1/4**.
This is a negative result for the current Qwen prompt/protocol on
information-seeking selection, not evidence that Qwen cannot perform active
learning generally.

The result matters because it blocks an inflated autonomy claim: the previous
meta-objective result did not show that Qwen can invent or pursue an
information-seeking objective. The experiment and raw-response-free artifact
are at `evals/live_qwen_information_gain_selection.py` and
`artifacts/live_qwen_information_gain_selection.json`.

The transfer check added four new episodes with six hidden mechanisms and new
probe partitions. Qwen reached **1/8** across the combined eight episodes,
while the same simple heuristic reached **8/8** and the deterministic random
control reached **2/8**. Qwen again selected `probe_alpha` in seven of eight
episodes. This held-out result makes the negative finding stronger: it is not
just a single prior/table artifact. Aggregate:
`artifacts/live_qwen_information_gain_selection_v2.json`.