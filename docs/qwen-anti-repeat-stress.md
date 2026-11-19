# Anti-repeat stress test with a restricted action vocabulary

## Question

The paired anti-repeat A/B did not activate the controller because six labels
were available for six calls and Qwen selected unique labels. This stress test
reduces the action vocabulary to two opaque labels but keeps six calls. By the
pigeonhole principle, repeated actions must occur.

## Contract

For each of three objectives, baseline and controller use the same two-label
mapping and start from the same zero vector. The evaluator computes the exact
best score reachable by toggling only those two hidden bits (`restricted_oracle`).

- baseline: repeats are always executed;
- controller: duplicate `explore` requests are blocked; explicit `revisit`
  requests are allowed;
- both variants keep only strict score improvements.

The two arms use independent live Qwen calls. Raw provider responses were not
saved.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three paired objectives, two labels, six calls per arm.

| episode | baseline best/restricted oracle | controller best/restricted oracle | baseline revisits | controller blocked | controller revisits |
|---:|---:|---:|---:|---:|---:|
| 1 | 2/2 | 2/2 | 4 | 0 | 4 |
| 2 | 6/6 | 6/6 | 4 | 0 | 4 |
| 3 | 3/3 | 3/3 | 4 | 0 | 4 |
| **exact** | **3/3** | **3/3** | **12** | **0** | **12** |

All 36 provider calls were valid. Repetition pressure was present: each arm
revisited labels four times per episode. Qwen explicitly marked all controller
repeats as `revisit`, so the block branch was not activated.

## Interpretation

The restricted task was solved by both arms, but this does not demonstrate an
anti-repeat benefit. The controller and baseline had identical exact rates and
the controller blocked zero requests. The model complied with the explicit
revisit contract rather than attempting duplicate exploration.

This is still useful for protocol design: it separates “repetition occurred”
from “the runtime blocked repetition”. It also confirms that the controller does
not silently mutate state when a deliberate revisit is requested; all executed
moves remained incumbent-safe.

The anti-repeat refusal path remains unmeasured. Nothing here supports an AGI
claim; the restricted oracle, labels, and action protocol are all researcher
defined.

## Next step

Run a refusal-only controller that exposes no `revisit` option. With the same
two-label/six-call pressure, duplicate requests must be blocked. Compare its
blocked count and reachable score against the baseline, and treat the result as
controller evidence only—not model capability evidence.
