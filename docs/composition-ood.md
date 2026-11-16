# Stage 18 — compositional out-of-distribution transfer

## Background

The earlier sealed-family benchmark asks the learner to identify one hidden
operation. That is useful, but it is not a sufficient test of generality: a
system can memorize a catalogue of single-rule families and still fail when a
new task requires composing known skills.

This stage changes the unit of evaluation from a single rule to a **typed
program**. Each family has a trusted primitive inventory, while the hidden
target is a composition such as `sort_asc -> reverse`. Holdouts use new values
and the composition is not provided as a training label.

> **Callout — honest scope:** this is a stronger falsifiable benchmark, not an
> AGI claim. The DSL is finite and its reference implementations are local.

## Intuition

After demonstrations, several typed programs may still explain the evidence.
The learner must not guess merely because one program seems plausible. It
selects a probe that partitions the remaining programs, obtains the answer
from the trusted oracle, and updates the version space. It predicts only when
all survivors agree.

The same mechanism now works over sequences of operations. A program is valid
only when the output type of one primitive matches the input type of the next.
Model output is never evaluated as Python, shell, or arbitrary code.

## Code

- `src/compositional_space.py` defines the typed primitive registry, bounded
  program enumeration, version-space filtering, unanimous prediction, active
  probe selection, and stale-probe rejection.
- `src/open_world_families.py` defines seeded sequence, text, and record
  environments whose targets are compositions rather than single rules.
- `evals/compositional_transfer.py` compares passive evidence with one active
  discriminating probe using a local exact oracle.

The safety boundary is the `Primitive` registry: names select pre-registered
functions; arbitrary expressions, imports, and generated code are not
accepted.

## Verification

Run from the repository root:

```text
python evals/compositional_transfer.py
python -m compileall -q src evals tests
python - <<'PY'
from evals.compositional_transfer import run
report = run(2026)
for item in report["families"].values():
    assert item["active"]["false_accepts"] == 0
    assert item["active"]["correct"] == item["active"]["cases"]
PY
```

In the checked local run, active evidence reached 9/9 holdouts with zero false
accepts. The passive baseline reached 1/9 and abstained on 8/9; that baseline
is deliberately conservative and is not presented as a competitive agent.

The repository environment did not include `pytest`; syntax compilation and
an equivalent direct assertion run were used instead. No network or API key
was needed for this stage.

## What this establishes — and what it does not

It establishes a reproducible composition-OOD gate: the harness can test
whether a learner recombines typed skills and whether active evidence reduces
uncertainty without accepting a wrong answer.

It does **not** establish open-world intelligence, natural-language grounding,
autonomous scientific learning, or AGI. A serious next barrier is to replace
the fixed DSL with a validated declarative interface and run the same tests in
independently implemented environments, while preserving the no-arbitrary-code
boundary. Even passing that barrier would be evidence about a capability, not
proof of AGI.
