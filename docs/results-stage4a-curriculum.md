# Stage 4a — open-ended curriculum: live results (Adaption `deepseek-v4-flash`, 2026-12-01)

The agent now **invents its own practice task families** (`src/curriculum.py`), then
learns skills for them with the Stage 3b loop. Run: `evals/open_curriculum.py --model adaption`
(n_val=20 + 10 harder per family, n_test=30 per split). Artifacts: `docs/results/cur2/`.

## 1. Families the model proposed

Over two proposal rounds (round 1 crashed later on an API timeout; its 3 admitted families were
kept and round 2 added 3 more), 6 of 9 proposals were admitted:

| proposed family | verdict | reason |
|---|---|---|
| longest_common_subsequence | admitted | agreement 90% on easy instances |
| count_inversions | admitted | agreement 100% |
| minimum_coin_change | admitted | agreement 100% |
| count_palindromic_substrings | admitted | agreement 100% |
| count_distinct_permutations | admitted | agreement 100% |
| count_primes_in_range | admitted | agreement 100% |
| count_derangements | rejected | only 10% distinct tasks |
| grid_paths | rejected | only 63% distinct tasks |
| count_trailing_zeros_factorial | rejected | only 57% distinct tasks |

**Independent label audit** (`evals/audit_labels.py`, hand-written reference solvers, not
model code): **0 label errors in 1,800 generated tasks** (300 per family, easy + hard).

## 2. Learning on 8 families (2 built-in kept for the no-forgetting check + 6 invented)

| family | test before | test after | OOD before | OOD after |
|---|---|---|---|---|
| arithmetic | 87% | 100% | 77% | 100% |
| to_binary | 43% | 100% | 30% | 100% |
| longest_common_subsequence | 93% | 100% | 0% | 100% |
| count_inversions | 83% | 100% | 27% | 100% |
| minimum_coin_change | 93% | 100% | 97% | 100% |
| count_palindromic_substrings | 87% | 100% | 33% | 100% |
| count_distinct_permutations | 93% | 100% | 63% | 100% |
| count_primes_in_range | 87% | 100% | 73% | 100% |
| **mean (strict)** | **83%** | **100%** | **50%** | **100%** |
| **mean (lenient)** | **95%** | **100%** | **59%** | **100%** |

8 skills accepted (one candidate rejected by the static check, then fixed on retry); no
regression; library reloaded from disk; 0 failed API calls; 888 model calls in total.

## 3. Is the baseline just under-budgeted? (ablation)

Most baseline OOD failures were **empty replies**: the model spent the default
`max_output_tokens=16384` entirely on reasoning (`status=incomplete`). With
4x the budget (65,536 tokens; first 10 OOD tasks of each family; `evals/budget_ablation.py`):

| family | OOD lenient @16k | OOD lenient @64k | learned skill |
|---|---|---|---|
| longest_common_subsequence | 0% | 0% | 100% |
| count_inversions | 27% | 40% | 100% |
| count_palindromic_substrings | 33% | 80% | 100% |

At 64k, 4 of 30 calls failed with server errors, and each call took minutes. A learned
skill answers in milliseconds with 0 model tokens. So part of the gap is budget, but even
with 4x the budget, direct reasoning remains far below the verified program.

## What this does and does not show

- **Shows:** a closed loop that (a) invents new verifiable task families, (b) rejects bad
  ones, (c) learns skills that transfer to larger unseen instances, (d) without forgetting,
  with every step logged and reversible.
- **Caveats:** the invented families are all "algorithmic counting" tasks, the domain where
  code beats in-head reasoning. Gold labels come from model-written generators; the
  independent audit found them correct here, but the in-loop safeguard is only the 60%
  agreement check. One model, one run. **Not** evidence of general intelligence.
