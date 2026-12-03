# Self-verification as a family-independent procedure (CI, 2026-12-03)

`evals/self_verify.py`: solution A, an independent "literal" implementation B, ~40 fuzzed inputs mutated from the
public examples, and model arbitration on disagreements (up to 3 rounds). Hidden tests are used only to grade.
6 self-found coding families, 12 fresh tasks each (72):

| arm | pass |
|---|---|
| direct | 82% |
| self_verify | 81% |

**A and B disagreed on only 2 of 72 tasks.** Where A was wrong, the "independent" literal version B was usually wrong
**in the same way**: the errors come from *misreading the specification* (for example, which queue length counts),
not from implementation slips, and a second reading by the same model repeats the same misreading. Agreement between
two outputs of one model is therefore not evidence of correctness.

Per family, queue_shrink 8 -> 5 and survive_prefix 9 -> 10; the rest are equal (noise about ±25 pp per family).

## Verdict

Self-verification by the same model **does not help** on these blind spots. Correlated errors defeat self-consistency.
What did help, in every experiment, was an **external** signal: hidden or public tests, the Lean kernel, or
oracle-verified memory. For generality this points to procedures that obtain *external* evidence on a new family:
asking for clarifying examples, executing the spec's own worked examples more aggressively, or consulting a
different model as B (decorrelated errors). Not a procedure that only re-reads its own interpretation.

## Cross-model B (run 47067005037, same 72 tasks, same seed as the run above)

| arm | pass | A/B disagreed at first |
|---|---|---|
| direct | **72%** (82% on the identical tasks in the previous run) | – |
| self_verify (same model as B) | 81% | 7 tasks |
| cross_verify, B = glm-5.2 | 76% | 3 tasks |
| cross_verify, B = qwen3.5-397b | 79% | 5 tasks |

**The biggest number here is the noise.** "direct" on the *identical* 72 tasks scored 82% in one run and 72% in the
next (queue_shrink 8/12 vs 2/12). With aggregate run-to-run noise of about ±10 pp, none of the verification arms is
distinguishable from direct, and a different model as B did not produce more disagreements (3–5 of 72). Other models
apparently share the same misreadings of these specs.

**Methodology consequence:** effects under ~10 pp cannot be claimed from single runs of this size. From now on,
procedure comparisons use repeated runs and report a bootstrap confidence interval (`src/stats.py`).
