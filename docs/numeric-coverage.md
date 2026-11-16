# Numeric coverage is a policy choice

The structured gate fixes one class of error: it does not apply a learned
program to a task with a different program shape. It does **not** prove that a
finite set of traces identifies a unique function over every possible number.

For example, these traces are consistent with both:

- the ordinary program `p0 * p1`; and
- a piecewise alternative that multiplies inside the observed numeric box but
  adds outside it.

The second function is synthetic and intentionally uninteresting. Its purpose
is to make the epistemic boundary visible: structure identifies a program
family, not an unlimited empirical guarantee.

## Bounded experiment

`evals/numeric_coverage.py` compares two policies on the same hold-outs:

- `unbounded_structure`: reuse whenever the program structure is observed;
- `range_guard`: additionally require each operand to be within the observed
  min/max range for its positional slot.

The range guard is safer against the synthetic alternative, but abstains on
perfectly ordinary multiplication such as `17 * 23`. The unbounded policy has
higher coverage, but its safety depends on the declared hypothesis family
(`mul` really meaning mathematical multiplication), not only on the traces.

This is not a claim that the calculator is piecewise. It is a test of whether
that assumption is explicit. A future implementation should make the policy a
configuration with an audit record rather than silently choosing one.

## Verification

Run:

```text
python evals/numeric_coverage.py
```

The output should show the coverage/safety trade-off for both policies. No
network calls, credentials, or external services are involved.
