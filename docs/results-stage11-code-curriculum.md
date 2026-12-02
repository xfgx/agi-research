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

## Lesson gate (two CI runs on the same 4 admitted families; 8 train, 6 validation, 12 test tasks per family)

| arm | run 1 (gate leaked across families) | run 2 (lessons tagged by family) |
|---|---|---|
| direct | 73% | 71% |
| **memory** (own verified solutions) | **100%** | **100%** |
| lessons (all, ungated) | 90% | 94% |
| gated lessons | 81% | 79% |
| memory + gated lessons | 96% | 100% |
| repair | 96% | 98% |
| memory + repair | 100% | 100% |

- **Run 1 bug:** lessons were matched to families by word overlap, so the gate kept a *queue_shrink* lesson for
  *reduce_until_one*. Fixed: lessons are now tagged with the family they were learned on.
- **Run 2:** the gate kept exactly one lesson, for queue_shrink ("L is the length before popping"; validation
  3/6 -> 6/6). On the test set queue_shrink went from **4/12 direct to 10/12** with that single lesson, a real fix of
  a real misconception. For the other families no lesson beat "no lesson", so none was kept.
- **Noise calibration:** for reduce_until_one, "gated lessons" sent *exactly the same prompt as direct* (no lesson was
  kept), yet scored 8/12 vs 11/12. Sampling noise at n = 12 is about ±25 pp per family, so small per-family differences
  here are not evidence. The aggregate "gated lessons 79%" is below direct for the same reason.
- **Robust finding, replicated in both runs:** memory of the agent's own hidden-verified solutions takes these blind
  spots from 71–73% to **100%**, including queue_shrink 4/12 -> 12/12.

Conclusion: verified experience (solutions) is the reliable learning signal. Lessons can fix a specific misconception
when oracle-gated, but their measurable effect here is within noise except on queue_shrink. More tasks per family are
needed to tell lesson effects apart from sampling noise.
