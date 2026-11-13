# Structured program IR

## Why residue is not enough

A residue-aware gate can learn that `compute` was decorative when the executed
program remained unchanged. But token-level residue still treats language as a
bag of clues. A composition such as `then halve it` can change the program while
leaving the operator `times` untouched.

## Representation

The narrow IR represents expressions as trees:

```text
4 times 11
→ Multiply(p0, p1)

4 times 11 then halve it
→ Divide(Multiply(p0, p1), 2)

4 times 11 squared
→ Power(Multiply(p0, p1), 2)
```

A skill is reused only when the candidate tree is structurally equal to a tree
observed in a verified execution trace. Unknown language is an abstention.

The gate exposes an explicit numeric coverage policy:

- `structure_only` (the default) reuses a verified structure for new operand
  values. This is the high-coverage mode and assumes the declared arithmetic
  operator has the intended semantics.
- `structure_plus_range` additionally requires every positional operand to be
  inside the min/max range observed for that learned program. This is a
  fail-closed mode for experiments where numeric extrapolation is not yet
  justified.

The range policy is deliberately not enabled by default: it prevents
`17 * 23` after training only on small examples, even when ordinary
multiplication is the intended hypothesis. The choice must therefore be
measured and recorded rather than hidden inside the parser.

## Safety invariant

> Same operator and same numbers do not imply same program. Reuse requires
> structural equality of the verified program representation.

## Verification

```text
python evals/program_ir.py
python -m pytest tests/test_program_ir.py
```

The evaluator covers same-structure paraphrase, division composition, exponent
composition, cross-domain addition, positional equal-literal binding, and an
unknown formulation.

## Limits

This parser intentionally supports only a small arithmetic grammar. It does not
claim natural-language understanding. Constants, units, variables, tool calls,
side effects, and multi-step plans need separate typed IR nodes and held-out
verification before they can be admitted.
