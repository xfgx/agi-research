# Stage 5 — robust skill use under paraphrase (live, 2026-12-01)

**Problem found.** Learned skills recognise tasks by a literal pattern. When `deepseek-v4-flash`
paraphrased held-out OOD test tasks (keeping all data identical, so gold is unchanged), the
literal skills fired on **0 of 76** paraphrases and every task fell back to direct reasoning.

**Fix: Router** (`src/router.py`). One short model call rewrites the request into a known skill's
canonical format. The rewrite is accepted only if the named skill actually fires on it **and** the data
(quoted strings and integers, ignoring format constants) is identical to the request's data. The
answer always comes from the verified skill; anything else falls back to the model.

`evals/paraphrase_robustness.py`, 8 families (2 built-in + 6 self-invented), 10 large OOD tasks
per family, paraphrases that fail the data check are discarded:

| run | paraphrases kept | base | literal skills | skills + router | wrong routed answers |
|---|---|---|---|---|---|
| v1 (seed 2000), first router prompt | 76/80 | 59% | 59% | 95% | 0 / 59 |
| v2 (same tasks), prompt + constant-handling fixed | 76/80 | 59% | 59% | 99% | 0 / 74 |
| **fresh confirmation (seed 3000), unchanged v2 router** | 72/80 | **58%** | 58% | **99%** | **0 / 71** |

(lenient accuracy; strict is 49% -> 99% on the fresh set)

v2 was tuned after inspecting v1 failures on the same tasks (arithmetic requests declined; a bug
where the always-present coin "1" broke the data check), so v2 alone would be optimistic. The fresh
seed-3000 run, with no further changes, is the number to quote.

Per family on the fresh set (base -> skills + router): LCS 0% -> 100%, palindromic substrings 22% -> 100%,
inversions 17% -> 83%, distinct permutations 50% -> 100%, to_binary 70% -> 100%, arithmetic 89% -> 100%,
primes 90% -> 100%, coin change 100% -> 100%.

**Safety property observed:** across 204 routed answers in all runs, the data-preservation check let
through **no wrong answer**. Every routing failure became a fallback, never a silent error.

**Limits.** Paraphrases are model-generated, with data kept verbatim; real users may give data in other
forms (numbers in words, data spread across messages), which the router currently declines. Routing costs one
short model call per non-literal request. Against a per-call code tool (Stage 4b) accuracy is still
comparable; the router makes the cheaper, audited skill path usable for free-form requests.
