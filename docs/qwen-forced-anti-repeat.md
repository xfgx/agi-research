# Forced anti-repeat refusal-path A/B

## Question

The prior two-label stress run made Qwen explicitly request `revisit`, so the
runtime's duplicate refusal branch remained dormant. This experiment removes
the `revisit` option from the controller protocol. With two available labels and
six calls, duplicate requests must be refused after the first two distinct
labels.

## Contract

Baseline and controller use the same hidden objective and the same two-label
mapping. Both start from zero and get six Qwen calls.

- **baseline:** duplicate labels execute and may be scored;
- **controller:** every label may execute at most once; later duplicates are
  blocked without evaluating the hidden objective;
- both arms keep executed mutations only when they strictly improve the
  incumbent.

The evaluator computes a restricted oracle over the four states reachable by
toggling the two mapped bits. This avoids comparing either arm with the global
six-bit optimum, which is unreachable under the restricted vocabulary.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.
Three paired objectives, two labels, six calls per arm; raw provider responses
were not saved.

| episode | baseline best/oracle | controller best/oracle | baseline revisits | controller blocked | invalid baseline/controller |
|---:|---:|---:|---:|---:|---:|
| 1 | 2/2 | 2/2 | 3 | 4 | 1/0 |
| 2 | 1/1 | 1/1 | 4 | 4 | 0/0 |
| 3 | 5/5 | 5/5 | 4 | 4 | 0/0 |
| **exact** | **3/3** | **3/3** | **11** | **12** | **1/0** |

The refusal branch was activated exactly as intended: twelve duplicate requests
were blocked in the controller arm and no controller revisits were executed.
The controller evaluated fewer objective mutations but reached the same
restricted optimum in every episode.

## Interpretation

This confirms the **safety mechanism**, not a new model capability:

- the runtime can refuse duplicate exploration requests without changing state;
- the typed action boundary remains fail-closed;
- under this restricted two-label task, blocking duplicates did not change the
  restricted-optimum rate: 3/3 versus 3/3;
- no controller quality gain is demonstrated.

The baseline had one invalid call and eleven executed revisits; the controller
had zero invalid calls and twelve blocked requests. The comparison is small and
uses a deliberately restricted action vocabulary, so it should not be
extrapolated to general search or AGI.

## What this rules in and out

**Ruled in:** the refusal path is now dynamically exercised and observed.

**Not shown:** that anti-repeat improves unconstrained active search, that Qwen
has learned a general exploration strategy, or that the system has AGI-like
capabilities. The restricted oracle and action protocol remain researcher
defined.

## Next step

Restore a larger action vocabulary and fresh objective families, then measure
whether the same refusal policy reduces wasted calls without harming revisits
that are actually useful. Any claim must compare quality, evaluation cost, and
explicitly blocked requests separately.
