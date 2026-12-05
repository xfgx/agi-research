# Plan B: change the weights, test transfer to new families (design; not run yet)

## Why
Harness-level procedures (self-verification, cross-model B, owner questions) did not fix the shared misreadings,
and part of the harness gains may be a sandbox artefact (load audit pending). A harness only re-asks the same
model. The question only a weight change can answer: **do weights trained on verified solutions read new
specifications better?**

## What the platform allows (checked in the adaption SDK 0.20 code)
- AutoScientist: SFT (`instruction`) and DPO (`alignment`, preference pairs, supervised first and then preference),
  LoRA or full fine-tuning, `warm_start` from our checkpoint (enables iterated rounds).
- No online RL, so we use the offline equivalents: rejection-sampling SFT on oracle-passing solutions, and DPO on
  (passing, failing) pairs for the same prompt.
- No hosted serving of trained checkpoints: they are downloaded and evaluated locally. A 2B model on CPU is slow for
  code generation, so a self-hosted runner, ideally with a GPU, is the practical place for evaluation (docs/compute.md).

## Design (`evals/weight_learning.py`)
1. Families: the 6 self-found coding families plus newly generated ones (stage 11 generator), **split at family
   level** into TRAIN and HELD-OUT. Nothing from held-out families enters training; the builder asserts this.
2. Data: a teacher (deepseek-v4-flash via API) samples k solutions per TRAIN task. The oracle tests grade them.
   Passing solutions become SFT rows; (passing, failing) pairs become DPO rows.
3. Train: AutoScientist on the student (Qwen3.5-2B, the base already used in stages 8-9): SFT and SFT+DPO arms.
4. Evaluate locally: student base vs student + adapter on HELD-OUT families (fresh seeds), with public-example
   repair the same in both arms, and on TRAIN families for the sanity check and the forgetting check.

## Pre-registered criteria
- Transfer is claimed only if (adapter - base) on held-out tasks has a paired bootstrap 95% CI above 0.
- An in-family gain without held-out gain is reported as memorisation, not transfer.
- No regression beyond noise on the old families (existing champion/challenger rule).

## Steps
1. Get the load audit result (separates the sandbox artefact from real repair gains).
2. Generate more coding families so that held-out has >= 6 families.
3. `build` (API): about 6 train families x 30 tasks x k=4, roughly 720 teacher calls.
4. Launch AutoScientist runs (SFT through the existing `evals/distill.py launch`; the DPO launch with a preference-pairs dataset is still to be written).
5. Local held-out evaluation on a self-hosted runner.

## Pre-registered first training run (written before any training)

- **Student:** Qwen/Qwen3.5-4B with a LoRA adapter, AutoScientist `instruction` (SFT), 1 iteration. The floor check
  (run 47323900557, CPU, greedy, no thinking, 3,072 new tokens, 5 tasks per family) passed 28/60 tasks: not at floor,
  not at ceiling. Qwen3.5-2B passed 9/65.
- **Held-out families** (never in training): elementary_ca, instant_runoff, move_2048, queue_shrink, memory_game,
  remove_dominant. They were chosen *before training* as the families where the 4B base has room (mean hidden-test
  fraction 0.12-0.64) and to mix the teacher's kinds (easy / non-termination / true blind spot).
- **Train families:** chip_fire, parity_merge, prune_cyclic_peaks, reduce_coprime, reduce_until_one, remove_triplets,
  survive_prefix. That is 7 x up to 20 verified teacher solutions (seed 20000+), so nothing from the held-out families.
- **Evaluation:** base vs base + adapter, the same 8 tasks per family (seed 30000+), greedy, the same settings as the
  floor check. 6 held-out families plus 2 train families (reduce_until_one, remove_triplets) as an in-family sanity check.
- **Metrics:** per-task full pass and the hidden-test fraction. Paired bootstrap 95% CI over held-out tasks for
  (adapter - base). **Transfer is claimed only if the CI of the hidden-test fraction or of the pass rate is above 0.**
  A gain on train families alone is memorisation. With 48 held-out tasks, only large effects are detectable;
  a null result is "no detectable transfer", not "no transfer".
