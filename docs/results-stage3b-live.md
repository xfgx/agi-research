# Stage 3b — live results (Adaption, `deepseek-v4-flash`, 2026-12-01)

All numbers below are from real API runs via `evals/self_learning.py --model adaption`
(n_val=20 per family + 10 harder, n_test=30 per split, hard call budget).
Test seed 1000 and OOD seed 2000 are never seen by the Learner.

## Final run (live4): 6 families

| family | test before | test after | OOD before | OOD after |
|---|---|---|---|---|
| arithmetic | 80% | 100% | 80% | 100% |
| to_binary | 47% | 100% | 33% | 100% |
| caesar_shift | 70% | 100% | 83% | 100% |
| run_length | 100% | 100% | 67% | 100% |
| count_vowels | 73% | 100% | 90% | 100% |
| sort_numbers | 97% | 97% | 100% | 100% |
| **mean (strict)** | **78%** | **99%** | **76%** | **100%** |
| **mean (lenient)** | **96%** | **100%** | **89%** | **100%** |

5 skills accepted, 1 candidate rejected (used `nonlocal`, blocked by the static check;
fixed on retry). No family regressed. Library reloaded from disk for the "after" score.
Learning cost: 216 model calls. After learning, skill-covered tasks need **0 model calls**.

## How to read this honestly

- **Strict** = exact match with the expected string. Most of the strict gain is
  **output-format compliance**: the base model often answers correctly but wraps it in
  prose ("83 in binary is 1010011.") or quotes.
- **Lenient** = expected answer appears anywhere in the reply (generous to the baseline).
  The lenient gain is the better estimate of **real capability gain**: test 96% -> 100%,
  OOD 89% -> 100%. It comes mostly from longer / larger OOD inputs (run_length 67% -> 100%,
  to_binary 77% -> 100%, arithmetic 93% -> 100%) and caesar_shift (77% -> 100%).
- These families are procedural and verifiable by construction, which is exactly where
  program skills shine. This shows **learning from experience with verified transfer to
  harder unseen inputs inside known families**; it does **not** show open-ended generality.

## Earlier runs (same code unless noted)

| run | families | strict test | strict OOD | lenient test | lenient OOD | note |
|---|---|---|---|---|---|---|
| live1 | 6 original | 75% -> 100% | 73% -> 99% | – | – | no lenient metric yet |
| live2 | 6 original | 74% -> 99% | 71% -> 99% | 98% -> 100% | 93% -> 100% | showed gain is mostly format |
| live3 | 5 incl. hard | 76% -> 100% | 66% -> 95% | 94% -> 100% | 84% -> 95% | **found a gap**: run_length looked solved in-distribution (val 100%) so it was skipped, but OOD was 73% |
| live4 | 6 incl. hard | 78% -> 99% | 76% -> 100% | 96% -> 100% | 89% -> 100% | fix: Learner also practices on a harder slice (own seed) |

## Known limits / next steps

1. Families are hand-written generators; next: let the model propose new task families
   (with generators it must also verify) — open-ended curriculum.
2. Tasks need a programmatic checker; extend to tasks verified by tests/critics, not gold strings.
3. Sandbox is research-grade (AST allowlist + isolated subprocess, empty env, rlimits);
   move to container/nsjail without network before scaling.
4. Single model, single seed per run; repeat across seeds/models for variance.
