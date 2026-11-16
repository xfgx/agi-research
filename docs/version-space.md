# Scoped version-space gate

## Background

Stage 3 currently keys a skill by a normalized task string. A more general
skill learner needs to retain more than one explanation of its training traces:
several programs can agree with the same examples. The version-space gate keeps
all surviving slot bindings and only reuses a skill when they unanimously agree
on the candidate input.

That agreement is necessary but not sufficient. A multiplication hypothesis can
unanimously produce `391` for `17 + 23` if the gate extracts numbers and ignores
the operator. The gate therefore scopes hypotheses by an operator observed in an
executed trace. An unrecognized or unobserved operator causes abstention.

> **Safety invariant:** unknown applicability is a reason to abstain, never a
> reason to reuse a cached skill.

## Intuition

From `5*5=25` and `9*9=81`, all four two-slot bindings are still possible:
`p0*p0`, `p0*p1`, `p1*p0`, and `p1*p1`. The example `3*7=21` eliminates the
aliased bindings, leaving `p0*p1` and `p1*p0`. They agree on `17*23`, so the
scoped gate returns `391`.

For `17+23`, the learned multiplication space is irrelevant. The gate sees a
new operator with no learned space and returns `None` rather than applying
multiplication to the two numbers.

## Code

`src/version_space.py` contains:

- explicit arithmetic operators, without `eval`;
- operator detection for symbols and a small phrase lexicon;
- one hypothesis space per observed operator;
- unanimity-based prediction and fail-closed abstention.

`evals/version_space.py` replays every permutation of the cached training traces
and includes synthetic adversarial addition hold-outs. The hold-outs are not
claimed to be model-generated observations.

## Verification

Run:

```text
python -m pytest tests/test_version_space.py
python evals/version_space.py --traces evals/traces_real.jsonl
```

The expected safety result is zero false admissions. The test suite also checks
same-operator generalization, symbolic and worded cross-domain inputs, unknown
phrases, and aliased prefixes.

## Limitations

This first version supports binary arithmetic only. It does not yet solve
composition, constants such as `/2`, unit conversion, natural-language
ambiguity, or a full paraphrase lexicon. Those cases must remain abstentions
until a separate, tested representation is added.
