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

## Pre-registered re-test "eval4" (written before any eval4 run; next step 3 of results-weight-learning-1.md)

Why: eval3 had only 48 held-out tasks, and one held-out family (remove_dominant) has a look-alike in train. Both the
null transfer result and the exploratory negative far transfer (-20 pp on 5 families) need a cleaner, larger test.

- **Model and adapter:** unchanged. The same Qwen3.5-4B base and the same LoRA (AutoScientist 459867ed). No retraining,
  so this tests the existing adapter, not a new recipe.
- **Held-out split v2** (`evals/wl_split.py` -> `docs/results/weight_learning/split_v2.json`): every generated
  family not in train, plus all 16 hand-written templates in `src/codetasks.py` (10 easy as `builtin:*`, 6 hard as
  `hard:*`). A family is excluded as a look-alike if its spec word-set Jaccard to any train family is >= 0.30, or if it
  has the structural "repeatedly rewrite/delete at the smallest qualifying index" pattern. Only remove_dominant is
  excluded (0.34). The other 21 are below 0.25.
- **Tasks:** 8 per family, fresh seeds 40000+ (eval3 used 30000+). 168 held-out tasks per arm. Same settings as eval3:
  CPU, greedy, no thinking, 3,072 new tokens, identical tasks for base and adapter.
- **Primary analysis** (`evals/wl_analyze.py`, paired bootstrap 95% CI over the 168 tasks, adapter - base):
  - Transfer is claimed only if the CI of the pass rate or of the hidden-test fraction is above 0.
  - Negative transfer is claimed only if the CI of the pass rate or of the hidden-test fraction is below 0. This
    replicates or refutes the eval3 exploratory finding.
  - Otherwise: "no detectable effect". The expected CI half-width at n = 168 is about ±9 pp (eval3: ±17 pp at n = 48).
- **Secondary (reported, not claims on their own):** (a) the 16 hand-written templates alone. None of them appeared in
  any training or earlier evaluation, so this is the cleanest replication. (b) The 5 generated families alone, on fresh
  seeds, for a direct comparison with eval3. (c) Families at ceiling, where base passes 8/8: only negative transfer can
  show there.
- **Cost and approval:** 42 CPU jobs (21 families x 2 arms). From eval3's per-task times (about 0.3-18 min), this is
  roughly 10-40 CPU-hours. The adapter download is the only Adaption API call. `run-wl-eval4.yml` runs only after a
  push to `claude/run-wl-eval4`, which needs explicit owner approval and a runner (`vars.RUNNER`, docs/compute.md;
  hosted Actions minutes were exhausted).

## Pre-registered "self-train 1" (step 2: the student's own reasoning traces; written before the run)

- **Data:** Qwen3.5-4B (thinking on, T = 0.7, top-p 0.95, 4,096 tokens, k = 8) solves fresh tasks of the 7 TRAIN
  families (seeds 20000+, in rounds of 20 tasks per family). A sample is kept only if its think block closes and
  the answer passes **all** public and hidden tests. Up to 3 distinct solutions are kept per task, and at most 300
  rows per family. The target is 1,200 rows (platform minimum 1,000). The budget is 4,000 samples or 120 minutes.
  No held-out family is generated (asserted).
- **Training:** one AutoScientist SFT run, 1 iteration, LoRA (platform-derived hyperparameters), with the trace as
  `reasoning_trace`. If the platform rejects that column, the trace is embedded as a think block in the completion.
  The log records which variant ran.
- **Evaluation:** base vs trained (merged LoRA), vLLM, greedy, **thinking on**, 6,144 new tokens. The 21 held-out v2
  families x 8 tasks (seed 40000+, the same tasks as eval4), plus reduce_until_one and remove_triplets as an
  in-family sanity check.
- **Primary:** paired bootstrap 95% CI over the 168 held-out tasks (adapter - base). Transfer is claimed only if the
  CI of the pass rate or of the hidden-test fraction is above 0. Harm is claimed only if it is below 0. Otherwise
  "no detectable effect".
- **Mechanism (reported):** the rate of replies that hit the token cap, base vs trained. A gain that comes only from
  shorter, terminating reasoning still counts as transfer of reasoning control, and is reported as such.
