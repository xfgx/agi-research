# Independently generated sealed families

## Background

The previous multi-family replay used three hand-designed fixtures. That is
useful for debugging, but it leaves a risk of unconsciously tuning the policy
to those exact examples.

This stage separates the family generator from the policy. A seed creates
typed rules, probe domains, and hidden instances. The evaluator sees the
generated family object, but reports only aggregate metrics and a short digest.

## Generated families

The current generator produces:

- a sequence transformation family with identity, reverse, ascending sort,
  and rotation;
- a text transformation family with identity, reverse, character sort, and
  uppercase;
- a record transformation family with identity, swap, and typed projections.

The initial examples are deliberately chosen to be aliased: sorted sequences,
palindromic strings, and symmetric records. The target rules are not inferred
from the report; they are used only by the trusted local verifier.

## Quota windows

`QuotaWindow` and `QuotaController` enforce explicit maximum calls and maximum
reported cost. When a window is exhausted, the runner stops rather than
silently spending from an unlimited budget. Multiple windows can represent
separate approved quota periods.

## Limitations

The generator is deterministic and local, so it is not yet independent of the
researcher's code. The next step is to have the API propose candidate typed
families, validate their schemas and reference behavior locally, and then run
the policy inside a separate quota window. Generated code must never be
executed; only a trusted evaluator for the accepted schema may run.