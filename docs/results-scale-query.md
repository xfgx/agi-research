# Scale probing: are the residual errors scale errors? (pre-registered, then run live)

Follow-up to [results-active-query.md](results-active-query.md). There, owner questions about *small* inputs did not
help on queue_shrink / memory_game. The hidden tests in these families are half "hard": queue_shrink has up to 100
elements with values up to 1000; memory_game has 100k-300k turns, where an O(turns^2) or list-scanning solution
times out.

## Procedure (\`evals/scale_query.py\`)

- \`public_repair\`: baseline. Repair against the public examples.
- \`scale_passive[k]\`: plus owner labels on k inputs made by *scaling up* the public examples' arguments (longer lists,
  numbers x10..x3000, capped). This needs no knowledge of the family. The owner declines inputs its reference cannot
  answer within 2 s.
- \`scale_active[k]\`: A and a literal B are run on 24 scaled inputs. The owner is asked only where A and B disagree,
  or where A raises or times out while B answers (<= k questions).
- Repair feedback in every arm names the failing input and whether the code was wrong, raised, or timed out
  (2 s per input).
- Diagnostics for every final solution: easy vs hard hidden tests, and wrong / raise / timeout counts (5 s per test).
  The official grade is unchanged (\`run_tests\`, as in earlier runs).

## Pre-registered analysis

- 80 fresh tasks (seed 9000, 40 per family), 3 repeats, k = 6, rounds = 2, \`--max-calls 4000\`.
- H1 (diagnosis): the scale hypothesis is supported if most public_repair failures pass all easy hidden tests and fail
  only hard ones ("hard_only" > half of the failures).
- H2 (fix): scale_passive or scale_active > public_repair only if the paired 95% CI is above 0; scale_active >
  scale_passive only if \`vs_scale_passive\` has its CI above 0.

## Run 47167712967: INVALID (instrument bug), kept for the record

The sandbox caps CPU at 5 s per child process (RLIMIT_CPU). `timed_outputs` ran all inputs in one child with a 2-5 s
alarm *per input*, so a few slow inputs killed the whole batch. That had two effects:
- the diagnostics reported 68-79 "load_error"s per arm, which mostly mean "slow or looping", not "does not load";
- repair feedback in all arms could say "the code does not load" for code that was only slow, which is **false
  feedback**. The official grade (`run_tests`) was unaffected, but every arm's repair loop was.

Observed (not interpretable as an arm comparison): public_repair 67.9%, scale_passive 69.6%, scale_active 65.0%; all
differences n.s. queue_shrink public_repair fell to 43% (89-92% in earlier runs). Whether this comes from the false
feedback or from the different tasks (seed 9000) is **not known**.
Raw: [results/active_query/scale.json](results/active_query/scale.json).

**Fix:** every input runs in its own child, and the diagnostic limit is 4 s, below the cap. A regression test
covers this. **Re-run:** same pre-registered design, same seed 9000.

## Re-run 47208100959 (instrument fixed; 1,528 calls, 0 failed calls)

| arm | pass | per run | questions / task | vs public_repair [95% CI] |
|---|---|---|---|---|
| public_repair | 68.3% | 66 / 68 / 71% | 0 | – |
| scale_passive[6] | 75.0% | 80 / 74 / 71% | 6.0 | +6.7 pp [+0.4, +12.9] |
| scale_active[6] | 67.5% | 65 / 71 / 66% | 0.36 | -0.8 pp [-7.5, +6.2]; vs passive -7.5 [-14.2, -0.4] |

**H1 (scale errors) is rejected.** Of 76 failing public_repair solutions, 0 failed only on hard tests, and 0 timed out.
68 of them **did not load at all** (`load_error`), even with per-input children.

**Second instrument problem, found by this diagnosis:** `check()` in scale_query reported a failed static check only
as "the code does not load", without the reason. `run_tests`, which runs the repair in active_query, passes the reason
on (e.g. `import not allowed: typing`; the sandbox whitelist rejects `from typing import List`). That fits
public_repair on queue_shrink at 46-47% here versus 89-92% with the reason-giving loop. So the arm comparison above
again ran with degraded feedback in **all** arms. The +6.7 pp for scale_passive meets the pre-registered CI rule,
but it is **not claimed** as a gain while this confound is open.

**A larger question this raises:** part of the earlier "repair" gain (72 -> 94%, 45 -> 89%) may be the model removing
imports the sandbox disallows, rather than fixing its reading of the spec. Pre-registered check, `evals/load_audit.py`:
one direct attempt per task on the same task sets (6 families @ seed 500; residual families @ 7000 and @ 9000).
Record the static-check reasons, and the grade after a purely mechanical normalisation (drop typing/__future__ imports
and annotations). If normalised-direct is close to public_repair, the repair gain is mostly an artefact.

## Load audit result (run 47301831165; 232 direct calls, 0 failed calls)

| task set | direct | after normalisation | failures | of which "no code" |
|---|---|---|---|---|
| 6 families @ seed 500 | 83% | 83% | 12 | **11** |
| residual @ seed 7000 | 39% | 39% | 49 | **47** |
| residual @ seed 9000 | 49% | 49% | 41 | **36** |

- **The typing-import hypothesis is rejected.** There are no disallowed imports, and normalisation rescues 0 tasks.
- **New finding: 94 of 102 direct failures (92%) are replies from which no code block could be extracted.** When the
  model does return code, it is almost always correct here. This changes the reading of earlier results:
  - the "repair" gain (72 -> 94%, 45 -> 89%) is mostly the repair loop asking again after a reply with no code, not a
    better reading of the spec;
  - the "blind-spot" families and the self-verification / owner-question findings may partly measure a reply-format or
    output-budget failure, not spec misreading. This is not settled until we know *why* there is no code.
- Next pre-registered diagnostic, `evals/no_code_diag.py`: residual @ 7000 (80 tasks). Record the response status,
  incomplete reason, output tokens and reply tail, with the default output budget vs `max_output_tokens=32000`.
  If no-code replies are "incomplete" and disappear with the larger budget, the blind spots were mostly an output-budget
  artefact.

## Why there is no code (run 47306071453; residual @ 7000, 80 tasks x 2 arms)

| output budget | pass | replies with code | no-code replies | pass among replies with code |
|---|---|---|---|---|
| default (16,384 tokens) | 44% | 37/80 | 43, **all** `incomplete: max_output_tokens`, 16,384 reasoning tokens, 0 characters of text | 35/37 |
| max_output_tokens = 32,000 | 57% | 48/80 | 32, all incomplete at 32,000 reasoning tokens | 46/48 |

**Verdict:** on these "blind-spot" families the model mostly does **not** misread the spec. It **reasons without
terminating** until the output budget is spent and returns no answer. When it does answer, 95-96% of answers are
correct. Doubling the budget recovers only part of the loss (+13 pp). The rest keeps reasoning past 32k tokens.

**Consequences for earlier results (corrections):**
- The stage 11 "blind-spot" admission and the families built on it measured non-termination under a token budget as
  well as wrong code. The two cannot be told apart from the pass rate alone.
- "Repair" (72 -> 94%, 45 -> 89%) works mostly because a second call after an empty reply usually terminates.
- Self-verification, cross-model B and owner questions all start from a first reply that often does not exist, which
  explains part of why they could not help. The "correlated spec misreadings" explanation in results-self-verify.md
  is **at best partial** and should be re-tested with complete replies.
- The large run-to-run noise of "direct" is consistent with random non-termination.

Pre-registered follow-up, `evals/budget_arms.py` (same 80 tasks): default vs retry-while-incomplete (<= 3 calls) vs
a brief-reasoning instruction vs a 64k budget. Report pass rate, reasoning tokens per task, and the paired CI vs default.

## Remedies for non-terminating reasoning (run 47310563538; same 80 tasks)

| arm | pass | vs default [95% CI] | replies with code | calls / task | queue_shrink | memory_game |
|---|---|---|---|---|---|---|
| default | 46% | – | 41/80 | 1.00 | 9/40 | 28/40 |
| retry3 (re-ask while incomplete) | **76%** | **+30.0 pp [+16.3, +43.8]** | 67/80 | 1.74 | 30/40 | 31/40 |
| brief (short reasoning + literal simulation) | 70% | +23.7 pp [+6.2, +40.0] | 64/80 | 1.00 | **39/40** | 17/40 |
| budget64k | 68% | +21.2 pp [+7.5, +35.0] | 58/80 | 1.00 | 19/40 | **35/40** |

(The "tokens per task" printed in the log comes from the API usage field. It is not used for conclusions.)

**Verdict (CI rule):** all three remedies beat default. The best single change is to re-ask while incomplete:
+30 pp for 1.74 calls per task. The effect depends on the family:
- queue_shrink: in default, replies with code were **9/9 correct**, so its whole "blind spot" was non-termination. The brief
  instruction removes it (39/40).
- memory_game: the brief instruction **hurts** (17/40: fewer complete replies and 8 wrong). The large budget helps most (35/40).
  So a long reasoning is sometimes *needed* there, and on queue_shrink it is a loop.

**What this means for the research line:** the dominant failure on our self-found "blind spots" is a reasoning *control*
problem (when to stop, how much to think), not missing knowledge or a misread spec. That is a property of the weights
and their training, which makes it a concrete target for Plan B: teach the model to finish. Distilling complete,
verified answers obtained by retry / brief / large budget should, in principle, transfer across families, because
"stop looping" is not family-specific. This is a hypothesis to test on held-out families.
