# Plan B, first training run: weights trained on verified solutions (Qwen3.5-4B LoRA)

**Setup (pre-registered in plan-weight-learning.md):**
- Teacher data, run 47426660624: deepseek-v4-flash, complete replies only, oracle-tested. 1,074 verified solutions
  from the 7 TRAIN families. An earlier attempt with 136 rows (run 47426477676) was rejected by the platform, which
  needs at least 1,000 rows.
- Training: AutoScientist SFT, Qwen/Qwen3.5-4B LoRA, 1 iteration (run 459867ed-855c-41c2-acab-1557de6812a9,
  platform win rate 0.68).
- Evaluation, run 47452990676, CPU: greedy decoding, no thinking, 3,072 new tokens, the same 8 tasks per family
  (seed 30000+) for base and adapter. 128 LoRA modules attached in every adapter job.

| family | split | base pass | adapter pass | base hidden frac | adapter hidden frac |
|---|---|---|---|---|---|
| reduce_until_one | train | 6/8 | **8/8** | 0.77 | 1.00 |
| remove_triplets | train | 0/8 | **8/8** | 0.30 | 1.00 |
| remove_dominant | held-out | 0/8 | **8/8** | 0.13 | 1.00 |
| elementary_ca | held-out | 5/8 | 1/8 | 0.68 | 0.27 |
| instant_runoff | held-out | 2/8 | 0/8 | 0.74 | 0.31 |
| move_2048 | held-out | 1/8 | 0/8 | 0.49 | 0.38 |
| queue_shrink | held-out | 2/8 | 1/8 | 0.35 | 0.25 |
| memory_game | held-out | 0/8 | 0/8 | 0.11 | 0.09 |

**Pre-registered verdict:**
- Train families: +62.5 pp pass [+37.5, +87.5]. Training worked in-family.
- Held-out families (48 tasks): pass 20.8% -> 20.8%, diff 0.0 [-16.7, +16.7]. Hidden-test fraction -3.4 pp
  [-18.3, +11.6]. **No detectable transfer.**

**Exploratory (not pre-registered, so not claims):**
- *Near transfer:* remove_dominant went 0/8 -> 8/8. It is the held-out family closest to the train set (token overlap
  0.32 with prune_cyclic_peaks; the others are 0.13-0.21). It shares the pattern "repeatedly apply a rule at the
  smallest index that qualifies", like remove_triplets, reduce_coprime and prune_cyclic_peaks.
- *Negative far transfer:* on the other 5 held-out families the adapter is **worse**: pass -20 pp [-32.5, -7.5],
  hidden fraction -21.5 pp [-32.5, -11.0] (n = 40). elementary_ca fell from 5/8 to 1/8. Its replies are short and
  confident (about 200 tokens) but wrong.
- Together: SFT on verified solutions taught a *template* that helps on look-alike tasks and hurts on different ones.
  This is specialisation, not a more general ability to read specifications.

**Limits:** one student, one training recipe (1 iteration, platform-chosen hyperparameters), 8 tasks per family, greedy
decoding, and no thinking mode. The teacher's answers carry no reasoning traces, so the student learned answers, not
reasoning. That is the most likely reason no general skill transfers.

**Next steps suggested by the data:**
1. Mix in general code data, or the student's own correct answers on *all* families, to limit negative transfer.
2. Train with reasoning traces (`train_with_reasoning` is supported for Qwen3.5). That needs a teacher that exposes
   its reasoning, or the student's own reasoning traces, filtered by tests (rejection-sampling self-training).
3. Re-test with a larger held-out set and a split where no held-out family has a look-alike in train.
