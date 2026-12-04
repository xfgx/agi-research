# Re-assessment of the 13-family pool with complete replies (run 47320063865)

deepseek-v4-flash, 20 fresh tasks per family (seed 40000). Each task gets up to 3 calls while the reply is
`incomplete`, the remedy validated in run 47310563538.

| family | first call complete | correct among complete | pass (after retries) | kind |
|---|---|---|---|---|
| reduce_until_one | 80% | 100% | 100% | easy |
| queue_shrink | 45% | 100% | 85% | non-termination |
| elementary_ca | 100% | 100% | 100% | easy |
| survive_prefix | 80% | 90% | 90% | easy |
| instant_runoff | 100% | 95% | 90% | easy |
| memory_game | 60% | 100% | 85% | non-termination |
| move_2048 | 100% | 100% | 100% | easy |
| prune_cyclic_peaks | 70% | **63%** | 60% | **true blind spot** |
| chip_fire | **25%** | 94% | 75% | non-termination |
| remove_triplets | 95% | 100% | 100% | easy |
| parity_merge | 55% | 100% | 85% | non-termination |
| reduce_coprime | 100% | 100% | 100% | easy |
| remove_dominant | 85% | **75%** | 75% | **true blind spot** |

Rules (fixed before the run): true blind spot if correct-among-complete < 90%; non-termination if the first call
completes < 80% of the time.

**Reading:** of 13 families admitted as "blind spots", only **2** are blind spots in the sense of wrong answers. 4 are
reasoning that does not terminate, and 7 are solved once the reply is complete. With n = 20 per family, the
boundaries are noisy (±10-20 pp).

## Trainable models (AutoScientist, same run, read-only call)

SFT + DPO with reasoning traces (`train_with_reasoning`): Qwen3.5-2B/4B (LoRA or full), Qwen3.6-27B, Qwen3.6-35B-A3B,
Qwen3.5-122B-A10B, gpt-oss-20b/120b, Gemma 4 31B, Nemotron 3 Nano 30B. deepseek-v4-flash is **not** trainable, so
Plan B must use a different student. Trained checkpoints are only downloadable, not hosted, so evaluation runs on our
own hardware. Floor check of Qwen3.5-2B/4B on CPU: `evals/local_code_eval.py`, branch `claude/run-student-floor`.
