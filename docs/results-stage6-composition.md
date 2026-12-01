# Stage 6 — do skills compound? (live, 2026-12-01)

New capability: a skill may call already-verified skills, `call(family, task_text)`, inside the sandbox
(`src/sandbox.py`). Library skills load in the same isolated child process; call depth is limited; removing
a skill that others depend on is refused (`ProgramSkillLibrary.dependents`). On equal validation accuracy,
newer skills rank first, so a composite beats the basic skill it builds on. The gate guarantees no other
family loses accuracy.

Experiment (`evals/composition.py --model adaption --trials 3`): 3 composite families, each built from two
existing ones (local ground truth), learned **from scratch** vs **with the 9-skill library listed in the prompt**,
3 independent trials each (different training examples). The accepted skill was then tested on 30 unseen
large instances.

| composite | built from |
|---|---|
| lcs_of_binaries | to_binary + longest_common_subsequence |
| palindromes_in_binary | to_binary + count_palindromic_substrings |
| rle_inversions | run_length + count_inversions |

| condition | accepted | first try | skill-writing calls / trial | code lines | reused library | OOD accuracy |
|---|---|---|---|---|---|---|
| scratch | 9/9 | 8/9 | 1.11 | 23.8 | 0/9 | 100% |
| compose (library offered) | 9/9 | 9/9 | 1.00 | 24.7 | **1/9** | 100% |

## Finding (negative, and useful)

At this level of difficulty **skills do not compound**. The model re-implements a few lines (binary
conversion, an LCS DP) instead of calling the library, even when the library is offered. Its one reuse was
correct (`palindromes_in_binary` called `count_palindromic_substrings`). Offering the library made no
measurable difference: 1 extra first-try success in 9 is within noise.

Reuse should only pay off when a component is **expensive to re-derive**: long, subtle, or encoding learned
knowledge rather than a textbook algorithm. Our current families are all short textbook algorithms, so this
experiment cannot show compounding. The mechanism (sandboxed calls, dependency-safe rollback,
recency tiebreak) is in place and tested offline for when such skills exist.
