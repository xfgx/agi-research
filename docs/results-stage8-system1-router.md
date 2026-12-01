# Stage 8 — distilled System-1 router in the loop + first full live cycle (2026-12-01)

## 1. Distilling the orchestrator's expensive step

Each free-form request needs one big-model call to be routed to a verified skill (Stage 5). That step
was distilled into a small local model:

- **Teacher trajectories:** `deepseek-v4-flash` paraphrased 1,200 tasks (8 families, seed 7000) and routed them.
  1,111 paraphrases kept their data; **1,093 routings were verified end to end** (data preserved, skill fired,
  answer = oracle gold) and became SFT rows (`evals/distill_router.py build`).
- **Student:** AutoScientist LoRA on Qwen3.5-2B (best win rate 0.913).
- **Eval:** fresh paraphrases (seed 3000, never trained on). Every 3rd one was used for the CPU-bound local
  arms, giving 49 requests with the same family mix.

| router | routed correctly | wrong answers | fallbacks | latency / request |
|---|---|---|---|---|
| big model (`deepseek-v4-flash`, API) | 49/49 (147/147 on the full set) | 0 | 0 | 3.3 s |
| base Qwen3.5-2B (local CPU) | 7/49 | 0 | 42 | 1.9 s |
| **distilled Qwen3.5-2B LoRA (local CPU)** | **48/49** | **0** | 1 (data check caught it) | 9.8 s |
| chain: LoRA first, big model for the rest (`RouterChain`) | 49/49 | 0 | – | 1 API call per 49 requests |

So **98% of routing calls moved from the paid API to a local model** with no loss of correctness. Wrong
answers stay impossible by construction, because the student's output passes the same data-preservation
and skill checks. Latency is worse here only because the student runs on 4 CPU cores. On a GPU, a 2B model
is far faster than an API round-trip (not measured here).

## 2. Champion / challenger registry (`src/adapters.py`)

A distilled adapter replaces the current champion only if it beats it on held-out suites by a margin, has no
more wrong answers, and does not drop on any other recorded suite (no forgetting). Both adapters were
admitted against the base model:

| role | champion | held-out metric (base -> adapter) |
|---|---|---|
| router | qwen3.5-2b-lora-router-v1 | routed 14% -> 98%, wrong 0 |
| answerer | qwen3.5-2b-lora-answers-v1 (Stage 7) | test 27% -> 64%, OOD 6% -> 18% |

The answerer's outputs are **not** self-verifying. It may only be used where an oracle checks the answer
(e.g. Lean, tests) or as a first guess before a verified path.

## 3. First full live cycle (`src/pipeline.py`)

All 15 families (9 built-in + 6 self-invented), 6 probe tasks per cell, 285 model calls in total:

- **Constitution** verified.
- **Blind spots:** to_binary/hard 33%, caesar_shift/hard 33%, caesar_shift/easy 17% (confident and wrong).
- **Learned:** to_binary (val 23% -> 100%) and caesar_shift (70% -> 100%), both accepted on the 1st attempt.
- **Evolution:** 3 router forks (1.0 / 0.4 / 1.0 vs parent 1.0), so no merge. The weak fork was rejected.
- **Distillation export:** 500 oracle-verified rows ready for the next adapter.

An earlier cycle on built-in families only found **no blind spots** and correctly did nothing.

## Limits

- 49-request local eval (CPU budget). The router student was trained on the same 8 skill families it is tested
  on (with new wording and data). A new family needs new trajectories.
- The registry's "no forgetting" check needs recorded suites per role; today each role has one suite.
- The cycle is triggered manually; nothing runs in the background on its own.
