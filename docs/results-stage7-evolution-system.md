# Stage 7 — multi-layer evolution system (live, 2026-12-01)

This stage builds the architecture "immutable core + plastic periphery, grounded in external oracles,
blind-spot-driven curriculum, mode orchestration, fork evolution, System 2 -> System 1 distillation".
Every component was run live (Adaption `deepseek-v4-flash`, AutoScientist, local Lean and Docker).

| node | implementation | live result | verdict |
|---|---|---|---|
| Immutable core | `src/constitution.py` + `constitution.lock.json`: 6 core files sealed by SHA-256; gate threshold >= 0.95 enforced; periphery = whitelisted keys with bounds | all pipelines verify the seal before running; weakened gate refused (tests) | works; **tamper-evident, not tamper-proof** (see limits) |
| Formal oracle | `src/oracles.py`: Lean 4.36 kernel; rejects sorry/axioms/native_decide/escape hatches | `lean_linear`: direct proofs 20% / 35% (test / OOD) -> learned skill **100% / 100%** (accepted on the 2nd attempt after Lean error feedback). `lean_monotone`: all 6 candidate skills **rejected by Lean**, direct stays 65% / 85% | works; no false acceptance |
| Engineering oracle | Docker sandbox backend (`SANDBOX_BACKEND=docker`): no network, read-only FS, no capabilities, nobody user, mem/pids limits | skills run correctly in the container (test) | works |
| Blind-spot map | `src/blindspots.py`: answer + confidence per (family, difficulty) cell; blind spot = confidence >= 80 and wrong | 30 cells x 8 tasks. Targets: to_binary/hard, caesar_shift/easy, run_length/hard (25% each). Learned to_binary and caesar_shift, so those cells went to 0%; mean blind-spot rate 4% -> 2% | works, small effect (the model is rarely confidently wrong here) |
| Mode orchestrator | `src/orchestrator.py`: structure signature -> cheapest mode with acc >= 95% (skill / code tool / direct), learned from oracle feedback | test: direct 97% @ 0.0057 credits, always-code 100% @ 0.0019, orchestrator 100% @ 0.0018 (it chose the code tool for every unskilled structure) | works = matches the best fixed policy, no gain beyond it |
| Fork evolution | `src/evolution.py`: the model mutates the router policy; forks compete on an adversarial train set; merge only with a train gain and no loss on confirm | gen 0: no merge (one fork collapsed to 17%, rejected). Gen 1: merged. Held-out test **37/37 vs 36/37**, 0 wrong answers either way | mechanism works; the gain (1 task) is **within noise** |
| Distillation S2->S1 | `evals/distill.py`: 1,992 oracle-verified traces -> AutoScientist LoRA (r=16) on Qwen3.5-2B, 2 iterations, win rate 0.685; local CPU eval | strict, no tools, one pass: **test 27% -> 64%, OOD 6% -> 18%** (digit_sum 10% -> 100%, to_binary 30% -> 80%). Base errors are real wrong answers, not formatting | works; intuition does not extrapolate to larger inputs |
| One cycle | `src/pipeline.py`: constitution -> blind spots -> gated learning -> 1 evolution generation -> distillation export | offline test passes | each step ran live separately; the integrated cycle has **not** been run live as one job |

## Findings worth keeping

1. **The oracles do the real work.** Lean rejected every bad proof skill. The data-preservation check and
   the gate prevented every wrong merge. Nothing was accepted on the model's own judgement.
2. **The distilled adapter learns fast intuition, not algorithms.** It got much better in-distribution (27% -> 64%)
   but stays weak on larger inputs (18%). So "System 1" covers the easy bulk, and verified skills / code are
   still needed at the edge.
3. **Self-modification of the periphery is safe but not yet productive.** Evolution and the orchestrator converge to
   what is already best (the code tool, the original router) and refuse regressions. Real gains need a
   harder adversary or a richer genome.
4. **Two measurement artifacts were caught during the run.** The model often drops the `ANSWER:` label, which made
   correct answers look like confident errors, so the parser was fixed and the probe re-run. Markdown fences
   around Lean proofs counted as failures, so they are now stripped as formatting.

## Limits (honest)

- The seal is **tamper-evident**: anything with write access can re-run `seal`. For real enforcement, keep
  `constitution.lock.json` and the core files behind a protected branch / CODEOWNERS that this agent cannot
  approve.
- The Lean families are small (linear arithmetic, monotonicity); no Mathlib.
- Small samples (n = 8 to 37 per cell or set); one model; one run per experiment.
- The distilled adapter is evaluated locally and **not** yet used by the agent in its decision loop.
