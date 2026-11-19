# Guarded local search: Qwen chooses, runtime preserves the incumbent

## Question

The preceding mutation experiment gave Qwen one-bit mutation control over a
hidden binary objective. Qwen reached the exact optimum on 0/3 objectives, while
an exact bounded coordinate hill-climber reached 3/3. A possible confound was
that the model could accept a bad mutation and then reason from a degraded
incumbent. This experiment isolates that controller question.

## Contract

For each episode the runtime starts from `000000` and gives Qwen six bounded
calls. Qwen may select only a bit index. The runtime flips that bit and scores
the candidate using the hidden local objective. The runtime then applies the
following deterministic rule:

```text
if candidate_score > current_score:
    keep candidate
else:
    roll back to current vector
```

The model sees the candidate score, whether the move was accepted, and the
current/best incumbent in the next prompt. The objective formula is never
shown. The oracle and baselines are local evaluator-only computations.

This is intentionally a controller ablation. The rollback is supplied by the
runtime, not discovered by Qwen.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden objectives, six bounded model calls per objective; raw provider
responses were not saved.

| episode | Qwen best | oracle | hill-climb | random | accepted moves | rejected moves |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 14 | 14 | 7 | 2 | 4 |
| 2 | 10 | 18 | 18 | 17 | 2 | 4 |
| 3 | 14 | 19 | 19 | 5 | 4 | 2 |
| **total exact** | **0/3** | — | **3/3** | — | — | — |

All 18 API calls returned usable bit indices. The runtime rejected ten
non-improving mutations and accepted eight (episode-wise accepted moves are 2,
2, and 4; rejected moves are 4, 4, and 2). Qwen's best scores were 4/14, 10/18,
and 14/19.

## Interpretation

The guard prevents the model from losing the best current point, but it does
not make the search solve the hidden objectives. Relative to the prior
unguarded mutation run (12/14, 6/18, and 11/19), the guarded controller is not
uniformly better: it improved episode 3 but lost score on episodes 1 and 2.
The exact optimum rate remained 0/3.

This is a reproduced negative result, not evidence that Qwen cannot perform
local search in every interface. It shows that a minimal safety/controller
invariant—rollback of non-improving moves—is insufficient to supply the missing
search strategy. The deterministic hill-climber still wins because it evaluates
all one-bit neighbours and chooses the best improving direction; Qwen receives
only one selected mutation per call.

## What this does and does not establish

**Established by this run:**

- Qwen can return valid typed mutation choices for all 18 bounded calls.
- A fail-safe incumbent-preserving controller can be applied without allowing
  score regressions.
- The controller alone did not produce exact optimization on these three
  hidden objectives.

**Not established:**

- This is not a general intelligence test and does not measure AGI.
- Three objectives are too small for a capability claim.
- The result does not distinguish model limitations from the information
  bottleneck created by one mutation observation per call.
- No claim is made about external or production systems.

## Next experiment

The next clean comparison should expose the missing information explicitly:
keep the same six-call budget, but let the runtime return the scores of all six
one-bit neighbours for a Qwen-selected incumbent. Compare that controller
against the same interface with only the selected mutation score. If the model
improves only with the neighbourhood table, the gain belongs to tool-provided
information; if it still fails, the remaining issue is direction selection or
longer-horizon planning. Both variants must be compared with the deterministic
hill-climber and random baseline.
