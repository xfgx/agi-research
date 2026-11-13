# Stage 8: restricted computation and held-out multi-step tasks

## Background

The model planner and guarded executor now cover structured proposals and
registered tools. General agents also need computation, but executing arbitrary
model-generated Python would create an unsafe authority boundary.

The first Stage 8 tool is therefore intentionally narrower than a general
sandbox. It interprets a small arithmetic AST and rejects side effects. This
lets the harness measure computation without pretending that an in-process
Python interpreter is a security sandbox.

## Intuition

```text
model proposes code
  -> AST parser
  -> allowlisted arithmetic nodes
  -> resource bounds
  -> deterministic result
```

Imports, calls, attributes, loops, comprehensions, and file operations are not
part of the accepted language. Unknown syntax is a rejection, not an attempt
to guess the intended action.

The held-out benchmark adds two local multi-step tasks and one sensitive task.
The first two can complete through memory and calculator tools. The sensitive
write is expected to refuse without an approver.

## Code

`RestrictedCodeRunner` supports bounded numeric constants, variables, simple
assignments, unary operators, and arithmetic binary operators. It does not use
`eval` or `exec`.

The runner limits:

- source length;
- AST node count;
- exponent size;
- absolute numeric magnitude;
- finite numeric values only.

`evals/multistep.py` runs a small held-out suite through the same
`TaskExecutor`, `SafetyGate`, and `PlanVerifier` used by planned model tasks.

## Verification

The tests cover valid arithmetic, rejected effectful constructs, numeric
resource bounds, and the multi-step benchmark. The expected benchmark result
is:

```text
cases=3, accepted=2, refused=1
```

This is a local capability test, not evidence of general intelligence.

## Alternatives

### Run arbitrary Python in a subprocess

| Pros | Cons |
|---|---|
| Broader language coverage | A subprocess is not automatically a secure sandbox |
| Familiar execution semantics | Requires OS isolation, limits, and a separate threat model |

### Do not expose computation

| Pros | Cons |
|---|---|
| Smallest attack surface | Prevents useful tool-assisted reasoning |
| Easy to audit | Gives no evidence about multi-step computation |

The restricted interpreter is a deliberately narrow intermediate step.

## Suggested reviewers

The repository maintainer should review the accepted AST surface. A security
reviewer should treat this as a restricted evaluator, not as a replacement for
kernel/container isolation.

## Quiz

<details>
<summary>1. Is RestrictedCodeRunner a general Python sandbox?</summary>

No. It is a small AST interpreter for bounded arithmetic and rejects most
Python constructs.
</details>

<details>
<summary>2. Why is the sensitive held-out case refused?</summary>

Because `write_note` is externally effective and no approver is configured.
</details>

<details>
<summary>3. What does the benchmark measure?</summary>

It measures a small multi-step execution contract and fail-closed behavior, not
AGI or broad real-world planning ability.
</details>