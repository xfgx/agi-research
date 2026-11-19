# Neighbourhood-guided local search

## Question

The previous score-only mutation interfaces gave Qwen one feedback value for
one selected mutation. Qwen reached 0/3 exact optima, while a deterministic
coordinate hill-climber reached 3/3. This follow-up keeps the same hidden
objectives and six-call budget but exposes the missing local information.

## Contract

At every step the runtime computes all six one-bit neighbours of the current
vector and includes their candidate scores in the next Qwen prompt. Qwen still
selects exactly one bit index. The runtime applies that mutation and keeps it
only when the score strictly improves; otherwise it rolls back. The objective
formula and global optimum remain hidden from Qwen.

The hill-climbing baseline uses the same evaluator-only neighbour computation,
but deterministically selects the best improving neighbour. Random uses the
same finite objective space and fixed seed. No raw provider response is saved.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden pseudo-Boolean objectives; six bounded model calls per episode.

| episode | Qwen best | oracle | hill-climb | random | accepted moves | rejected moves | invalid calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 14 | 14 | 7 | 4 | 2 | 0 |
| 2 | 18 | 18 | 18 | 9 | 5 | 1 | 0 |
| 3 | 14 | 19 | 19 | 15 | 3 | 1 | 2 |
| **total exact** | **2/3** | — | **3/3** | — | — | — | **2/18** |

Qwen reached the exact optimum on 2/3 objectives. Sixteen of eighteen API
calls returned usable choices; two calls in episode 3 were invalid under the
bounded parser and did not produce a mutation.

## Interpretation

The contrast with the score-only mutation run is informative:

- score-only mutation: Qwen 0/3 exact, with one selected mutation score per
  call;
- neighbourhood table: Qwen 2/3 exact, with all six one-bit candidate scores
  exposed per call;
- deterministic hill-climbing: 3/3 exact.

This supports a narrow causal interpretation: supplying a complete local
neighbourhood makes the finite search task substantially easier for Qwen. It
also shows the boundary of the result: the deterministic controller still
wins, one episode failed, and the runtime performed the exhaustive local
comparison that the model could not reliably reproduce from sparse feedback.
The gain is therefore tool-assisted local optimisation, not open-ended
reasoning and not evidence of AGI.

The guard is still an effect boundary: Qwen cannot directly change the hidden
objective or execute arbitrary effects; it proposes an index and the runtime
checks the consequence before committing the state transition.

## Limitations

This is three researcher-generated six-bit objectives with a six-step horizon.
The finite neighbour table is a strong information aid and is close to giving
the model the relevant local answer. The result does not test transfer to new
representations, persistent world models, self-generated goals, or long-horizon
recovery. The two invalid calls also mean the model did not complete the same
number of effective decisions in every episode.

## Next clean test

To separate arithmetic from planning, keep the neighbourhood table but hide
candidate vector labels and randomise row order; then compare against the same
permutation with only the selected candidate score. A stronger follow-up would
use fresh objective families and a larger bounded action space, while retaining
exact verifiers and the deterministic controller baseline.
