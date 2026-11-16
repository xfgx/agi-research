# Prior-budget and adversarial residue experiment

## Motivation

Operator scoping closes the direct `17 + 23` transfer hole, but it is not a
complete applicability proof. A task can keep the same operator and change the
program: `compute 4 times 11 then halve it` is not the same skill as
`4 times 11`.

The experiment makes this boundary measurable. It counts the manually supplied
operator lexicon, policy calls, saved calls, abstentions, and false admissions.

## Modes

- `none`: no cached proposal; every test reaches the fallback policy.
- `minimal`: operator-only cache; it demonstrates the composition hole.
- `full`: operator scope plus a residue learned only when the executed program
  stayed identical. Unseen residue causes abstention.

The fallback in this file is a deterministic arithmetic oracle for evaluation;
it is not a model and makes no network calls.

## Rule

A residue is decorative only when an observed trace proves that the executed
program stayed unchanged. `compute` can become benign after observing
`compute 5 times 7`; `then halve it` and `squared` remain unrecognized and are
sent to the fallback policy.

> **Safety invariant:** unchanged surface structure is not enough. Any residue
> that has not been explained by an identical executed program blocks reuse.

## Verification

```text
python evals/prior_budget.py
python -m pytest tests/test_prior_budget.py
```

The minimal operator-only mode must produce false admissions on the composition
attacks. The residue-aware mode must produce zero false admissions while still
saving calls on known-safe multiplication paraphrases.

## Limitations

This is a small arithmetic experiment. It does not establish general agent
safety. The learned residue representation is intentionally simple and should
not be generalized to arbitrary natural language without a stronger semantic
parser and held-out validation.
