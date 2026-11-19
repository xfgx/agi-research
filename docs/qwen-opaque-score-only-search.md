# Opaque score-only action search

## Question

The opaque-label neighbourhood experiment reached 3/3 exact optima, but it gave
Qwen the score of every possible one-bit action at every step. This experiment
removes that assistance. Qwen must actively choose one opaque action and learn
from the single consequence returned by the runtime.

## Contract

For each episode, six opaque labels are randomly mapped to six hidden bit
mutations. The mapping is stable inside the episode but not disclosed to Qwen.
At each bounded call Qwen selects one label. The runtime applies the hidden
mutation, reports the candidate vector and score in the next prompt, and keeps
the state only when the candidate strictly improves the incumbent. No
neighbourhood score table is exposed.

The exact oracle, deterministic coordinate hill-climber, and random control are
local evaluator-only computations. Raw provider responses were not saved.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden objectives, six bounded calls per episode.

| episode | Qwen best | oracle | hill-climb | random | accepted moves | rejected moves | invalid calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 14 | 14 | 14 | 5 | 1 | 0 |
| 2 | 12 | 18 | 18 | 12 | 3 | 3 | 0 |
| 3 | 11 | 19 | 19 | 11 | 3 | 3 | 0 |
| **total exact** | **1/3** | — | **3/3** | — | — | — | **0/18** |

Qwen returned valid opaque labels for all 18 calls. It reached the exact
optimum in episode 1, but repeatedly selected an already-unproductive label in
episodes 2 and 3 after receiving negative consequences.

## Interpretation

Removing the precomputed neighbourhood table reduced exact performance from
3/3 to 1/3 in this small fresh run. This is consistent with the hypothesis that
single-consequence feedback is an information bottleneck for the model's local
search. It also gives a concrete failure mode: Qwen can follow the opaque typed
contract and improve an incumbent, but it does not reliably maintain an
exploration policy after an unproductive action.

The result is not a claim that Qwen cannot perform black-box optimisation in
other interfaces. It is a bounded, researcher-defined test. The runtime still
controls all effects and the objective is finite and stationary. Nothing here
supports an AGI claim.

## Comparison with adjacent experiments

| interface | Qwen exact | key information supplied |
|---|---:|---|
| opaque neighbourhood labels | 3/3 | all six candidate scores each step |
| opaque score-only actions | 1/3 | one selected-action consequence each step |
| visible-index score-only mutation | 0/3 | one selected-action consequence each step |
| deterministic hill-climbing | 3/3 | evaluator-only full neighbourhood |

These are separate small live runs, so the rates are directional evidence, not
confidence intervals or a universal ranking.

## Next step

Add a bounded explicit `probe` action that reveals the consequence without
committing the mutation, then let Qwen decide whether to commit or try another
opaque action. Compare that two-stage active-experiment interface against the
current auto-commit interface at the same total observation budget.
