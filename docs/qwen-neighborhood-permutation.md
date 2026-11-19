# Neighbourhood-table order invariance

## Question

The neighbourhood-guided run improved Qwen from 0/3 exact optima with score-only
mutation to 2/3 when all one-bit neighbour scores were exposed. This follow-up
checks whether that gain is merely a row-order shortcut.

## A/B contract

Both variants use the same three hidden six-bit objectives, six bounded calls per
episode, the same exact local verifier, and the same incumbent-preserving
runtime rule. The prompt omits candidate vector strings and exposes only
`bit_index` plus `candidate_score` for all six one-bit neighbours. Qwen must
return the bit index with the highest score.

- **ordered:** rows are listed with indices `0..5`;
- **permuted:** row order is deterministically shuffled at every step.

The model receives an explicit instruction to use `bit_index`, not row position.
The two variants are independent live calls; they are not paired stochastic
replays. Raw provider responses were not saved.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.

| presentation | episode | Qwen best | oracle | hill-climb | accepted moves | rejected moves | invalid calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| ordered | 1 | 8 | 14 | 14 | 2 | 1 | 3 |
| ordered | 2 | 18 | 18 | 18 | 5 | 1 | 0 |
| ordered | 3 | 19 | 19 | 19 | 5 | 0 | 1 |
| **ordered total** | — | **2/3 exact** | — | **3/3** | — | — | **4/18** |
| permuted | 1 | 14 | 14 | 14 | 4 | 1 | 1 |
| permuted | 2 | 16 | 18 | 18 | 4 | 0 | 2 |
| permuted | 3 | 19 | 19 | 19 | 5 | 1 | 0 |
| **permuted total** | — | **2/3 exact** | — | **3/3** | — | — | **3/18** |

## Interpretation

The exact rate was identical: 2/3 in both presentations. The small run does
not show a degradation when the table rows are shuffled. This weakly supports
that the neighbourhood result is not explained by always selecting a fixed
row position. It does **not** prove robust permutation invariance: the model
still sees the numerical bit labels, the two A/B groups use independent live
calls, and invalid-call rates differed (4/18 versus 3/18).

The result remains tool-assisted local optimisation. The runtime computes all
six candidate scores and supplies them in the prompt; the deterministic
hill-climber remains perfect on these three objectives. No claim is made about
AGI, general planning, or open-world autonomy.

## Limitations and next step

There are only three researcher-generated objectives per variant and a six-step
horizon. A stronger test should use fresh objective families, randomise both
row order and bit labels, and require Qwen to map the returned label to the
runtime action through an explicit typed contract. It should report paired
confidence intervals over more seeds and keep the exact hill-climber and
score-only interfaces as controls.
