# Stage 4b — which learning mechanism actually helps? (live, 2026-12-01)

`evals/compare_mechanisms.py` runs **4 arms on the same tasks**: the three hardest self-invented
families (LCS, count_inversions, count_palindromic_substrings), large OOD instances, 10 per
family per split, same prompt, default output budget, lenient grading. T_pre = OOD seed 2000,
T_post = OOD seed 3000, practice = seed 5000 (all disjoint). Raw data: `docs/results/compare/compare.json`.

| arm | T_pre | T_post | empty replies (post) | credits / task | seconds / task |
|---|---|---|---|---|---|
| base `deepseek-v4-flash` | 17% | 37% | 19/30 | 0.0020 | 103 |
| + hosted `code_execution` tool | – | **100%** | 0/30 | 0.00009 | 4.3 |
| Adaption stack, agentic_memory + self_improvement ON | 23% | 23% (after practice) | 19/30 | 0.062 | 155 |
| **our learned program skills** (Stage 3b/4a) | **100%** | **100%** | 0/30 | **0** | **~0.001** |

Native self-improvement stack: a dedicated stack `stack/agi-research-si-eval` was created for this.
Between T_pre and T_post it practiced on 30 separate tasks with gold-answer feedback plus a request
to state a reliable method (it correctly described the DP for LCS, for example), then had 180 s to
build memories. Practice cost ~1.85 credits.

## Findings

1. **Direct reasoning fails on large instances.** Most failures are empty replies: the model spends
   the whole 16k reasoning budget without answering.
2. **Native memory / self-improvement did not help here.** 23% -> 23% after practice, below the plain base
   model on the same T_post set (37%), at ~30x the cost per task. Knowing the method ("use DP") does not
   make in-head execution of a 100x100 DP reliable. Small n (30 tasks): treat as indicative, not definitive.
3. **A per-call code tool matches the learned skills on accuracy.** So on these algorithmic families,
   our skill library does **not** beat "model + code tool" on accuracy. Its measurable advantages are
   **zero marginal cost and latency**, determinism, offline reuse, and every skill being validated, versioned
   and auditable before use (a per-call code tool writes fresh, unvalidated code every time).
4. Honest consequence for the roadmap: the value of the learned-skill loop has to be shown where it
   **compounds**: skills reused by other skills, a large volume of repeated tasks, or
   tasks where per-call code generation is unreliable. Accuracy on isolated algorithmic tasks is not that place.
