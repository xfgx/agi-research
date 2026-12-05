# Plan B eval4: re-test of the same adapter on 21 held-out families with no train look-alike

Pre-registered in `docs/plan-weight-learning.md` ("eval4") before the run. Run 47514836225 on a self-hosted
RTX 5090 (Vast.ai), owner-approved. The only API call was the adapter download (AutoScientist 459867ed).
Generation time was 43 minutes in total. Raw data: `docs/results/weight_learning/eval4/`.

**Invalid first attempt (run 47510881549, discarded):** on the self-hosted box the sandbox child (`env={}`) could not
load `libpython3.11.so` from the setup-python tool cache. Every task generation and every test therefore "failed", and
all scores were 0. A diagnostic job (`run-sandbox-diag`) found the cause. The fix registers the library path and adds
a **sandbox preflight** that fails the job if a known-correct solution does not pass, so this cannot score silently again.

## Primary result (pre-registered, 168 held-out tasks, paired bootstrap 95% CI, adapter - base)

| metric | base | adapter | diff | 95% CI |
|---|---|---|---|---|
| pass rate | 64.3% | 63.1% | -1.2 pp | [-6.0, +3.6] |
| hidden-test fraction | | | -1.2 pp | [-5.7, +3.3] |

**Verdict: no detectable effect, in either direction.** Both CIs include 0. There is no transfer, and the eval3
exploratory "negative far transfer" (-20 pp) is **not replicated**: any effect on held-out families is between about
-6 and +4 pp.

## Secondary (pre-registered as reported, not claims)

| subset | n | base | adapter | pass diff [CI] | hidden-frac diff [CI] |
|---|---|---|---|---|---|
| 16 hand-written templates (never seen before) | 128 | 80.5% | 79.7% | -0.8 [-5.5, +3.9] | +0.6 [-3.9, +5.2] |
| 5 generated families (eval3: -20 pp) | 40 | 12.5% | 10.0% | -2.5 [-12.5, +7.5] | -7.0 [-18.5, +4.4] |
| 9 ceiling families (base 8/8) | 72 | 100% | 100% | 0.0 | 0.0 |
| 12 non-ceiling families | 96 | 37.5% | 35.4% | -2.1 [-10.4, +6.2] | -2.1 [-10.0, +5.9] |

Per family (base -> adapter pass /8): josephus_var 5 -> 8, merge_intervals 5 -> 6, custom_edit 7 -> 5, odd_calendar
2 -> 0, digits_product 5 -> 4, queue_shrink 1 -> 0. The rest are equal. At n = 8, differences per family of 2-3
tasks are within noise.

## Interpretation and limits

- The SFT adapter (answers only, 7 "repeat a rule at the smallest index" families) is **specialisation without a
  measurable side effect** on dissimilar tasks. It neither helps nor (detectably) harms reading new specifications.
- The eval3 drop on the 5 generated families was most likely run noise. A partial hardware effect is also possible
  (eval3 ran on CPU, eval4 on GPU without the fused linear-attention kernels, which changes greedy decoding
  numerics). Within eval4, both arms used the same hardware, so the pairing is valid.
- 9 of 21 families are at ceiling for the base, which narrows the CI but adds no power for positive transfer. The
  informative part is the 12 non-ceiling families: -2.1 pp [-10.4, +6.2].
- Still one student, one recipe, greedy, no thinking.

## Next step suggested by the data

Positive transfer needs a different training signal, not a bigger test: step 2 of results-weight-learning-1.md,
rejection-sampled **reasoning traces** (the student's own, filtered by tests). A mixed-family dataset (step 1) is
lower priority now, because the negative transfer it was meant to fix did not replicate.
