# Anti-repeat controller ablation

## Question

The opaque score-only experiment reached 1/3 exact optima and showed repeated
unproductive labels. The next intervention adds a runtime controller: a label
marked `explore` may not be executed twice in one episode; a repeated label is
allowed only when Qwen explicitly marks it `revisit`.

This is deliberately an ablation of the controller boundary. Any improvement
must not be attributed to Qwen unless the controller is actually exercised.

## Contract

Qwen returns:

```json
{"action_label": "op_rav", "mode": "explore"}
```

The six labels are randomly mapped to hidden bits per episode. The runtime
blocks a duplicate `explore` request without querying the objective. A
`revisit` request is executed. All executed mutations remain fail-closed: a
score decrease cannot replace the incumbent.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three hidden objectives, six bounded calls per episode; raw provider responses
were not saved.

| episode | Qwen best | oracle | hill-climb | random | accepted moves | rejected moves | blocked duplicates | revisits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 14 | 14 | 12 | 4 | 2 | 0 | 0 |
| 2 | 18 | 18 | 18 | 8 | 5 | 1 | 0 | 0 |
| 3 | 19 | 19 | 19 | 11 | 5 | 1 | 0 | 0 |
| **total exact** | **3/3** | — | **3/3** | — | — | **0** | **0** |

All 18 typed calls were valid. Qwen selected six distinct labels in every
episode, so the anti-repeat branch was never activated.

## Interpretation

The run reached 3/3 exact optima, but this must be interpreted conservatively.
Because `blocked_duplicates = 0` and `revisits = 0` in every episode, the
runtime controller did not cause the observed success. The result is evidence
that Qwen followed the explicit explore-mode contract and avoided repeats in
this small run; it is not evidence that the anti-repeat policy repairs the
previous failure.

The relevant causal test is still pending: force or reproduce duplicate
requests under a paired baseline, then measure whether blocking them improves
outcomes at the same call budget. Until then, the controller should be treated
as an unexercised safety mechanism, not a capability.

Nothing in this experiment supports an AGI claim. The objective family is finite,
the labels and protocol are researcher-designed, and hill-climbing also scores
3/3.

## Next step

Run a paired A/B with the same objective seeds and opaque mappings: baseline
allows repeated labels, controller blocks duplicate exploration, and both use
identical prompts except for the controller contract. Report blocked/revisit
counts and exact outcomes separately. This is necessary before claiming that
anti-repeat improves active search.
