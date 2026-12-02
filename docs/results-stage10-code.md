# Stage 10 — open-ended coding tasks graded by hidden tests (live, CI, 2026-12-02)

Answers are **programs**; many are correct. A function counts only if it passes **25 hidden tests** (half on
larger or edge-case inputs) against a hidden reference implementation, run in the sandbox. 5 public tests are shown
and are the only repair feedback. Training stream: 40 tasks (seed 100); test: 40 fresh tasks (seed 200).
Model `deepseek-v4-flash`; runs in GitHub Actions (`experiment` workflow).

| arm (test, all hidden tests passed) | easy templates | **hard templates** |
|---|---|---|
| direct (one attempt) | 100% | **70%** |
| repair (≤ 3 rounds, public-test feedback) | 100% | 98% |
| memory (2 own hidden-verified past solutions as examples) | 100% | **82%** |
| memory + repair | 100% | **100%** |
| training stream verified (stored in memory) | 39/40 | 40/40 |

Hard templates, per template (direct -> memory -> repair -> memory+repair):

| template | direct | memory | repair | memory+repair |
|---|---|---|---|---|
| swapped_precedence ('+' binds tighter than '*') | **0/10** | 3/10 | 10/10 | 10/10 |
| josephus_var (growing step) | 4/6 | 6/6 | 6/6 | 6/6 |
| odd_calendar | 8/8 | 8/8 | 7/8 | 8/8 |
| custom_edit, multikey_sort, stack_vm | 16/16 | 16/16 | 16/16 | 16/16 |

## Reading

- **The easy templates are saturated** (100% direct): no learning can be measured there.
- **On the hard templates, experience transfers:** one attempt with the agent's own verified past solutions goes
  from 70% to 82% (+12 pp) on fresh tasks. With test feedback it reaches 100%. The gain is concentrated where the
  model's prior is wrong: with swapped precedence, the model confidently implements normal precedence (0/10).
  Its own past correct solution helps only partly (3/10); the failing public tests fix it (10/10).
- Caveats: n = 40 test tasks (6 templates); memory examples come from the same templates with different
  parameters, so this is **within-template transfer**, not transfer to new kinds of problems.

## Next (this PR)

Lesson memory (ExpeL-style): when a first attempt failed and the repaired one passed all hidden tests, the agent
writes a short lesson ("'+' binds tighter here; do not use standard precedence"). New arms `lessons` and
`memory+lessons` measure whether such distilled insights fix the prior on the *first* attempt.
