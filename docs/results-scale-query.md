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
