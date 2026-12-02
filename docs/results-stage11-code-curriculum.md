# Stage 11 — self-generated coding curriculum at the model's blind spots (live, CI, 2026-12-02)

`evals/code_curriculum_eval.py` (experiment run 46918681077, `deepseek-v4-flash`). The model proposed 9 coding
task families before the target of 4 was reached. **4 admitted**, 5 rejected:

| proposal | verdict | reason |
|---|---|---|
| reduce_until_one (list rewriting game) | **admitted** | grounded 12/12 easy; hard 2/3 (corroborated) |
| queue_shrink (queue simulation with a length-dependent rule) | **admitted** | grounded 12/12; hard 2/3 |
| elementary_ca (1-D cellular automaton on a ring) | **admitted** | grounded 12/12; hard 2/3 |
| survive_prefix (iterative removal against the prefix sum) | **admitted** | grounded 12/12; hard 2/3 |
| 3 proposals | rejected | not a blind spot: solved 3/3 hard tasks |
| 2 proposals | rejected | inputs not diverse (63%, 77%) |

Learning on the admitted families: training stream 23/24 hidden-verified, 7 lessons. Test: 32 fresh tasks
(8 per family); a task counts only if all 25 hidden tests pass.

| arm | pass |
|---|---|
| direct | 88% |
| **memory** (own verified solutions) | **97%** |
| lessons only | **81%** (worse than direct) |
| memory + lessons | 100% |
| repair (public-test feedback) | 97% |
| memory + repair | 100% |

## Reading

- The curriculum works as designed. It **discards families the model already masters** (3 of 9) and keeps ones
  where independent solutions disagree. Every admitted family is backed by a solution that agrees with the
  reference, so its failures are the model's, not the oracle's.
- **Verified experience helps** (+9 pp from memory of its own hidden-verified solutions).
- **Unverified lessons can hurt.** On queue_shrink the agent wrote *contradictory* lessons: "use the length before
  popping" vs. "recompute L after the pop". Lessons alone scored below direct. A lesson is model text, not an
  oracle-checked artifact. Next step: **gate lessons** like skills, keeping a lesson only if it raises held-out
  pass rate on its family.
- Small samples (8 tasks per family). Within-family transfer only.
