# Transfer test: does experience help on a family with NO own experience? (CI, 2026-12-02)

`evals/transfer_eval.py`, 6 self-found coding families. Training: 8 tasks per family (46/48 hidden-verified,
10 lessons). Test: 12 fresh tasks per family (72 total). In the *_other arms, memory hides everything learned on
the test task's own family.

| arm | pass (72 tasks) |
|---|---|
| direct | 81% |
| memory_same (own family's verified solutions) | **100%** |
| memory_other (other families' solutions only) | 74% |
| lessons_other (other families' lessons only) | 67% |
| memory_other + lessons_other | 86% |

Per family, direct -> memory_other: reduce_until_one 11 -> **6**, queue_shrink 7 -> 5, survive_prefix 9 -> 12,
memory_game 7 -> 7, the rest about equal.

## Verdict: no reliable transfer; experience from other families can interfere

- Experience is **family-specific**. Own-family memory reaches 100%, but other families' solutions and lessons do not
  raise the first attempt (74% and 67% vs 81% direct). The combined arm (86%) is within noise (about ±25 pp per
  family at n = 12).
- **Interference is real.** With unrelated solutions in the prompt, reduce_until_one dropped from 11/12 to 6/12.
- So what the system learns today is *specific knowledge*, not *general skill*. This is the honest boundary of the
  current mechanism.

## Implication

To generalise, the agent must store **procedures** that work on any family, not answers. The candidate tested next
is **self-verification**: write the solution plus an independent naive simulator of the spec, fuzz both on inputs
mutated from the public examples, and on disagreement decide per spec and fix. This uses no hidden tests and no
family-specific memory, so it applies unchanged to a brand-new family.
