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
