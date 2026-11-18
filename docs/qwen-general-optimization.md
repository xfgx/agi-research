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