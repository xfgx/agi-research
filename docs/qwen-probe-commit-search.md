# Opaque probe/commit search

## Question

The opaque score-only run let Qwen apply one hidden action per call and observe
its consequence. Qwen reached 1/3 exact optima and repeated an unproductive
label in two episodes. This experiment separates **information gathering** from
**state change**: a candidate can be inspected without committing it.

## Contract

Each episode has six probe rounds. In each round:

1. Qwen selects one opaque action label;
2. the runtime evaluates the hidden one-bit mutation without changing the
   incumbent;
3. Qwen receives the candidate vector and score and returns `commit` or
   `discard`;
4. the runtime commits only a strictly improving candidate when Qwen selected
   `commit`; otherwise it preserves the incumbent.

The six labels are randomly mapped to hidden bits per episode. The mapping is
stable but never disclosed. The objective formula and optimum remain hidden.

This uses two provider calls per completed probe round, so it is equal in six
observation rounds to the score-only run but **not equal in API-call cost**.
That distinction is recorded explicitly.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden objectives, six probe rounds per episode, 12 provider calls per
episode; raw provider responses were not saved.

| episode | Qwen best | oracle | hill-climb | random | committed | discarded | invalid calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 14 | 14 | 10 | 3 | 3 | 0 |
| 2 | 12 | 18 | 18 | 12 | 3 | 3 | 0 |
| 3 | 19 | 19 | 19 | 11 | 5 | 1 | 0 |
| **total exact** | **1/3** | — | **3/3** | — | — | — | **0/36** |

All 36 provider calls returned valid typed outputs. Qwen reached the exact
optimum only in episode 3. In episode 1 it repeatedly probed `op_zed` after the
same candidate had already been rejected; this is precisely the failure mode
the probe/commit separation was intended to test.

## Interpretation

Separating probe from commit did not improve the exact rate over the prior
opaque score-only run: both were 1/3. The explicit decision stage correctly
prevented regressions and allowed the model to discard some candidates, but it
did not reliably create an exploration policy or prevent repeated unproductive
probes.

This is a reproduced negative result for this particular intervention. It does
not show that probe/commit protocols are universally ineffective; the run is
small and the model receives only a local score consequence. It does show that
adding a second decision step is not, by itself, enough to turn sparse feedback
into robust active search.

The runtime remains fail-closed: Qwen proposes labels and decisions, while the
runtime owns the hidden mapping, objective evaluation, and commit invariant.
Nothing in this experiment is evidence of AGI.

## Comparison

| interface | Qwen exact | observation budget | provider calls |
|---|---:|---:|---:|
| opaque neighbourhood table | 3/3 | six full tables | 18 |
| opaque score-only auto-commit | 1/3 | six consequences | 18 |
| opaque probe/commit | 1/3 | six consequences + decisions | 36 |
| deterministic hill-climbing | 3/3 | evaluator-only neighbours | local |

These are small independent live runs and should not be treated as confidence
intervals.

## Next step

The next clean intervention is not another prompt variation: add an explicit
runtime novelty/anti-repeat policy as an ablation. Compare Qwen with and
without a controller that refuses a previously probed label until the model
requests a deliberate revisit. Attribute any gain to the controller, not to
Qwen, and keep the score-only and hill-climbing controls.
