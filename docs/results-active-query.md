# Active clarification: asking the task owner (pre-registered, not yet run live)

**Status: implemented and tested offline only. No live result yet.** The live run needs explicit approval
(paid Adaption API calls).

## Why

- Self-verification by the same model: 82% -> 81% (no gain). A different model as B: within noise.
  The errors are *misreadings of the spec* that all readers share ([results-self-verify.md](results-self-verify.md)).
- Every gain so far came from an **external** signal (tests, Lean kernel, oracle-verified memory).
- On a new family, the cheapest family-independent external signal is to **ask the task owner** about a few
  inputs. Hypothesis: asking about inputs where two readings disagree is worth more than the same number of
  random extra examples.

## Procedure (\`evals/active_query.py\`)

| arm | extra information | owner labels |
|---|---|---|
| direct | none | 0 |
| public_repair | repair against the 5 public examples (no new information) | 0 |
| passive[k] | k owner-labelled examples on random fuzzed inputs + same repair | k |
| active[k] | A vs an independent literal B on ~40 fuzzed inputs; ask the owner only where they disagree (<= k) + same repair | 0..k |

The owner is simulated by the family's \`reference\`, called only on the queried inputs. Inputs that coincide with
public or hidden-test inputs are never queried. Hidden tests are used only for the final grade.

## Pre-registered analysis

- Same 72 tasks (6 self-found families x 12, seed 500) for all arms, 3 repeats; per-task score = mean over repeats.
- Report each arm's pass rate, per-run spread, mean questions per task, and a paired bootstrap 95% CI vs \`direct\`
  and vs \`public_repair\` (\`src/stats.py\`).
- A gain is claimed only if the whole CI is above 0. "active beats passive" is claimed only if the CI of
  active - passive is above 0.
- Known limitation, stated in advance: A and B agreed on 65-70 of 72 tasks in earlier runs, so active may ask
  almost no questions. In that case the expected outcome is active ~ public_repair, and the useful finding is
  that disagreement-based question selection cannot find shared misreadings.

## Planned bounded run

\`experiment\` workflow, \`active_query\`, args:
\`--families docs/results/transfer/code_families_6.json --n-test 12 --repeats 3 --k 3 --rounds 2 --max-calls 3000 --out out/aq.json\`
Upper bound: about 12 model calls per task-repeat (72 x 3 x 12 = 2,592), hard-capped by \`--max-calls\`.
