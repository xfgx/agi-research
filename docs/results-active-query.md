# Active clarification: asking the task owner (pre-registered, then run live)

**Status: live run done** (GitHub Actions run 47105641421, `deepseek-v4-flash`, 2026-12-01, owner-approved).
Raw outputs: [results/active_query/](results/active_query/). The analysis rules below were written before the run.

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

## Result (run 47105641421; 72 tasks x 3 repeats; 1,270 model calls, 0 failed calls)

| arm | pass (mean of 3) | per run | owner questions / task | vs direct, diff [95% CI] | vs public_repair, diff [95% CI] |
|---|---|---|---|---|---|
| direct | 72.2% | 69 / 71 / 76% | 0 | – | -22.2 pp [-28.7, -15.7] |
| public_repair | **94.4%** | 96 / 94 / 93% | 0 | **+22.2 pp [+15.7, +28.7]** | – |
| passive[3] | 96.3% | 96 / 97 / 96% | 2.94 | +24.1 pp [+17.6, +30.6] | +1.9 pp [-1.4, +5.1] |
| active[3] | 96.8% | 97 / 97 / 96% | **0.06** | +24.5 pp [+17.6, +31.5] | +2.3 pp [-0.9, +6.0] |

Per family (mean pass): queue_shrink: direct 42% -> public_repair 89% -> passive 94% -> active 100%;
memory_game: 53% -> 78% -> 89% -> 83%. The other four families are at 97-100% with any repair.

## Verdict (by the pre-registered rules)

1. **Confirmed, large: repair against the spec's own public examples.** 72% -> 94%, with the whole CI far above 0, and
   stable across repeats. This needs no new information, since the examples were already in the prompt. Running the
   code on them, though, gives the external signal that re-reading the spec did not: in the earlier self-verification
   arms the model saw the same examples in the prompt but never ran its code on them. Most of the blind-spot gap
   on these families was "not checking the given examples", not "missing information".
2. **Not confirmed: owner questions on top of repair.** passive +1.9 pp and active +2.3 pp vs public_repair. Both CIs
   include 0, so no gain is claimed.
3. **Active vs passive: no claim.** The pre-registered paired CI for active - passive could not be computed, because
   this run saved only aggregates. Per-task outcomes are now saved (`_per_task`, `vs_passive[k]`) for the next run.
   The means differ by 0.5 pp, so no difference is expected. One observation is notable and descriptive only:
   active reached the same level with **0.06 questions per task versus 2.94**, about 50x fewer owner labels. A and B
   rarely disagreed (as predicted), so active mostly behaved like public_repair.
4. Methodology check: direct varied 69-76% across repeats (consistent with the ~±10 pp noise seen before). The repaired
   arms varied only 93-97%.

## Consequences

- Baselines that report "direct" without example-repair understate the model. From now on public_repair is the
  baseline that every procedure has to beat.
- The residual errors (about 3-6%) sit in memory_game and queue_shrink. Testing whether targeted owner questions help
  *there* needs more tasks from those families, a larger k, and per-task outcomes for the active - passive CI.

## Follow-up (pre-registered before the run): the residual families only

Question: on the two families where public_repair leaves errors (queue_shrink, memory_game), do owner questions help,
and does asking where readings disagree beat random owner labels for the same budget?

- Fresh tasks: seed 7000, 40 per family (80 tasks), 3 repeats, k = 6, rounds = 2, `--max-calls 3500`.
  Families file: `docs/results/active_query/families_residual2.json` (the same two family definitions).
- Claims: passive or active > public_repair only if the paired 95% CI is above 0, and active > passive only if
  `vs_passive[6]` has its CI above 0. Per-task outcomes are saved.
- Expectation stated in advance: A and B rarely disagree, so active will ask few questions; if active ~ public_repair
  while passive > public_repair, then disagreement is a poor question selector for shared misreadings.

### Follow-up result (run 47127726763; 80 fresh tasks x 3 repeats; 1,729 calls, 0 failed calls)

| arm | pass (mean of 3) | per run | questions / task | vs public_repair, diff [95% CI] |
|---|---|---|---|---|
| direct | 44.6% | 40 / 57 / 36% | 0 | -44.6 pp [-52.1, -37.1] |
| public_repair | **89.2%** | 90 / 86 / 91% | 0 | – |
| passive[6] | 85.8% | 86 / 81 / 90% | 5.60 | -3.3 pp [-10.0, +3.3] |
| active[6] | 87.9% | 90 / 84 / 90% | 0.58 | -1.3 pp [-7.1, +4.2] |

active - passive: +2.1 pp [-4.6, +8.7]. Per family: queue_shrink 36% -> 92% (repair) / 90% (passive) / 88% (active);
memory_game 53% -> 87% / 82% / 88%.

**Verdict (pre-registered rules):**
- Repair against public examples **replicates** on fresh tasks of the hardest families: +44.6 pp, CI far above 0.
- Owner questions **do not help**, even with k = 6 on exactly the families where errors remain. passive and active are
  at or slightly below public_repair; neither CI excludes 0. **No gain is claimed for active vs passive.**
- The prediction was partly wrong: active asked more often here (0.58 questions/task), but the answers did not
  turn into higher pass rates.
- Unconfirmed hypothesis for why: all questions are about *small* inputs, mutated from the easy public examples,
  while half of the hidden tests use large "hard" inputs. The remaining errors may only appear at scale (rare branches
  or timeouts). These runs did not save per-test failure types, so this is not verified.

**Overall conclusion of this line:** among the family-independent procedures tried here (self-verification,
cross-model B, owner questions), the only reliable gain is to *execute the code on the examples you already have,
then repair*. Extra information about small inputs adds nothing measurable on top.
