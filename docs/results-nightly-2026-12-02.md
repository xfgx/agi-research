# Nightly run with the coding cycle (manual dispatch, run 46949044409, 2026-12-02)

## Answer-task cycle
- Blind spots: reverse_string, caesar_shift, run_length. Learned: reverse_string. Library v6.
- Evolution: forks 0.89 / 0.06 / 1.00 vs parent 1.00, so no merge. The collapsed fork (0.06) was rejected.
- 1,500 verified traces exported. autodistill: **250 new rows < 300**, so it waits. Today's trace seed equals the
  earlier run's (same day), so most rows were duplicates and the de-duplication worked as intended.

## Coding cycle (`src/code_cycle.py`)
Frontier: 4 proposals. **2 new blind-spot families admitted:** `instant_runoff` (ranked-choice vote counting) and
`memory_game` (a turn-indexed recall sequence). Rejected: one too easy (3/3 solved), one invalid generator
(`ValueError` in `gen_args`). The curriculum now has **6** families.

Practice: 24/24 tasks hidden-verified, all stored in the persistent memory (24 solutions); 4 lessons.
Lesson gate (4 validation tasks per family) kept 2 lessons:
- queue_shrink: "compute L before popping" (validation 0/4 -> 3/4)
- memory_game: "use the previous turn index minus the last occurrence" (3/4 -> 4/4)

Test (36 fresh tasks, all 25 hidden tests must pass):

| family | direct | memory + gated lessons |
|---|---|---|
| queue_shrink | 2/6 | 6/6 |
| memory_game (new tonight) | 3/6 | 6/6 |
| survive_prefix | 4/6 | 6/6 |
| reduce_until_one | 5/6 | 6/6 |
| instant_runoff (new tonight) | 5/6 | 6/6 |
| elementary_ca | 6/6 | 6/6 |
| **total** | **69%** | **100%** |

So within one night the system found 2 new things it gets wrong, practised them, kept the verified experience, and
solved fresh instances of all 6 families. Caveats: n = 6 per family; within-family transfer (memory holds solutions
of the same families). Whether experience transfers to a family with **no** stored solutions is the next question.
