# Paired anti-repeat A/B experiment

## Question

The standalone anti-repeat run produced 3/3 exact optima, but no duplicate was
blocked, so it could not establish a controller effect. This paired test uses
the same hidden objective and the same opaque label-to-bit mapping for a
baseline and controller run in each episode.

## Design

For each of three objectives, both variants start from `000000` and receive six
bounded Qwen calls:

- **baseline:** Qwen chooses one opaque label; the runtime executes it and keeps
  only strict improvements;
- **controller:** Qwen returns a label plus `explore`/`revisit`; duplicate
  `explore` labels are blocked, while deliberate revisits are allowed.

The two variants use independent live API calls, so this is a paired evaluator
design, not a deterministic replay. Raw provider responses were not saved.

## Live result

Model: `stack:qwen3-5-397b-1` through the explicitly permitted Adaption API.

| episode | baseline best/oracle | controller best/oracle | baseline revisits | controller blocked | controller revisits |
|---:|---:|---:|---:|---:|---:|
| 1 | 12/14 | 12/14 | 0 | 0 | 0 |
| 2 | 7/18 | 14/18 | 2 | 0 | 0 |
| 3 | 15/19 | 15/19 | 0 | 0 | 0 |
| **exact** | **0/3** | **0/3** | **2** | **0** | **0** |

All 36 calls returned valid labels. The controller's scores were higher in one
pair (14 versus 7) and tied in the other two; mean best score was 13.67 for the
controller and 11.33 for baseline. Exact-optimum rate did not improve.

## Interpretation

The paired result does not establish an anti-repeat controller gain:

- exact rate stayed **0/3 versus 0/3**;
- the runtime blocked **zero** duplicate requests in the controller arm;
- the controller arm also requested zero revisits;
- therefore the controller's blocking branch was dormant.

The higher mean score in episode 2 is a useful observation but cannot be cleanly
attributed to runtime blocking. It may come from the changed prompt contract or
live model stochasticity. The baseline did revisit two labels; the controller
avoided revisits, but it did so without invoking the runtime block.

This is a properly measured negative result for the proposed causal claim: the
anti-repeat mechanism has not yet demonstrated that it improves search. The
runtime still owns all objective evaluation and commits fail-closed. Nothing
here is evidence of AGI.

## Next step

To activate the mechanism without biasing the claim, run a controller-only
stress variant where the model is deliberately allowed to request repeats and
compare automatic blocking with an explicit-revisit policy under the same
mapping. Report the number of blocked requests separately from quality; do not
count prompt-level avoidance as controller efficacy.
