# Opaque action-label neighbourhood search

## Question

The order-invariance run kept bit indices visible and therefore did not test
whether Qwen could follow a changing action vocabulary. This experiment hides
the bit index behind per-episode opaque labels and lets the runtime perform the
mapping.

## Contract

At each step the runtime computes all six one-bit candidate scores. The prompt
contains only:

```text
action_label=<opaque token>; candidate_score=<integer>
```

The six labels are randomly mapped to bit indices separately for each episode
and the rows are shuffled at each step. Qwen must select the label with the
highest candidate score. The runtime maps the label to the bit, evaluates the
mutation, and keeps it only if it improves the incumbent. The objective formula
and optimum are hidden from Qwen.

The labels are deliberately meaningless (`op_rav`, `op_tul`, etc.). The local
oracle, hill-climber, and random control remain evaluator-only.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden objectives, six bounded calls per episode; raw provider responses
were not saved.

| episode | Qwen best | oracle | hill-climb | random | accepted moves | rejected moves | invalid calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 14 | 14 | 12 | 4 | 0 | 2 |
| 2 | 18 | 18 | 18 | 13 | 5 | 1 | 0 |
| 3 | 19 | 19 | 19 | 18 | 5 | 1 | 0 |
| **total exact** | **3/3** | — | **3/3** | — | — | — | **2/18** |

All three completed episodes reached the exact optimum. Sixteen of eighteen
API calls returned usable labels; the two invalid calls were in episode 1 and
did not mutate the runtime state.

## Interpretation

This is a stronger result than the visible-index permutation test for one narrow
capability: Qwen followed a per-episode changing action vocabulary while using
the score table to select improving moves. The runtime's mapping and rollback
made the effect boundary explicit; Qwen never directly supplied a bit index or
performed an external effect.

The causal claim is limited. The runtime still computes the complete
neighbourhood and Qwen's decision is a finite “choose the maximum score” task.
The result therefore demonstrates typed tool use and local optimisation under
an opaque action mapping, not open-ended concept formation, general planning,
or AGI. The deterministic hill-climber also reached 3/3.

## Limitations

There are only three researcher-generated six-bit objectives, the objective is
stationary, and the model receives the exact local score table. Two invalid
responses reduce effective decisions in one episode. The labels are opaque but
not semantically grounded in a changing world; no long-horizon transfer or
self-generated objective is tested.

## Next step

Use fresh objective families and vary the action vocabulary across episodes,
then test whether Qwen can infer the mapping from action consequences rather
than receiving the complete neighbourhood score table. Keep score-only,
visible-index, deterministic hill-climbing, and random controls under the same
bounded budget.
