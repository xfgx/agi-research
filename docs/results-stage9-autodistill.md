# Stage 9 — automatic re-distillation with champion/challenger promotion (live, 2026-12-01)

`src/autodistill.py` is a persistent state machine (idle -> training -> evaluating -> idle). Each `tick` does one
step and returns, so it can run from a schedule. `scripts/nightly.sh` = verify core -> one evolution cycle -> one tick.

## Live run

1. **idle:** the first tick found only 258 new verified rows (below the 300 minimum; the rest overlapped
   with v1's data), so it **waited**.
2. The skills learned in the Stage 8 cycle (to_binary, caesar_shift) exported 500 more oracle-verified rows.
   The next tick merged 1,992 old + 633 new rows into 2,625 and launched AutoScientist (Qwen3.5-2B, LoRA).
3. **training -> evaluating:** succeeded, win rate 0.55 (v1: 0.69). Adapter downloaded.
4. **evaluating:** challenger and champion scored on all 9 families ever trained (test + OOD, 20 each, held-out seeds):

| family / split | champion v1 | challenger v2 |
|---|---|---|
| arithmetic test / ood | 75% / 40% | 40% / 30% |
| letter_count | 75% / 50% | 50% / 30% |
| reverse_string | 60% / 25% | 15% / 0% |
| sort_numbers | 100% / 20% | 95% / 5% |
| to_binary | 80% / 0% | 60% / 0% |
| digit_sum | 100% / 0% | 30% / 0% |
| count_vowels | 20% / 5% | 10% / 5% |
| run_length | 5% / 0% | 0% / 0% |
| caesar_shift (new) | 0% / 0% | 0% / 0% |
| **mean test** | **57%** | **33%** |

**Decision: v2 rejected** ("mean_test 0.33 does not beat 0.57"). The champion stays in service.

## Why v2 was worse, and what the gate prevented

v2 trained for **1 epoch / 22 steps**; v1's best checkpoint came from AutoScientist's 2nd iteration with
**3 epochs / 63 steps**. I had set `max_iterations=1` for the re-training to save time, and the result was an
undertrained adapter. Without the champion/challenger gate, this regression (digit_sum 100% -> 30%) would have
replaced a working adapter. The default is now `iterations=2`, and the epochs/steps of every candidate are logged.

Separately: caesar_shift stays at 0% for both. A 2B model in one pass does not learn per-character shifting
from about 300 examples. That family still needs the verified skill.

## Bugs found while running

- The evaluation step is long (local CPU generation). Calling `tick` under a short timeout killed it mid-way
  several times. Run evaluating ticks without a timeout (in the background); the state machine resumes safely.
