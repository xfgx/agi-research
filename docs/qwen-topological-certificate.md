# Qwen transfer to a different graph semantics

## Task

The coloring experiment tests a vertex-labeling constraint. This experiment
changes the certificate semantics completely: Qwen must return a topological
ordering of a directed acyclic graph. The local verifier checks that every
vertex appears exactly once and that every edge `(a,b)` places `a` before
`b`.

The DAG generator uses a hidden random order only to construct valid edges.
That hidden order is not sent to Qwen and is not needed for acceptance; any
valid topological order is accepted.

## Results

Three independent 10-vertex DAGs were evaluated:

| Seed | Edges | Valid topological orders | Random success | Qwen |
| ---: | ---: | ---: | ---: | ---: |
| 3001 | 17 | 1 | 0.000028% | accepted |
| 3002 | 26 | 1 | 0.000028% | rejected |
| 3003 | 26 | 1 | 0.000028% | rejected |

The exact random baseline is computed by subset dynamic programming over all
`10!` permutations. Qwen accepted **1/3** certificates. Seed 3001 required
two bounded retries; the other two returned no parseable certificate after
their retries.

## Interpretation

This is evidence that the model can transfer the general idea of producing a
machine-checkable graph certificate to at least one new graph semantics. It
is not evidence of open-ended abstraction: the task, representation, parser,
and verifier are all researcher-defined, and only one of three DAG instances
was accepted.

Aggregate:
`artifacts/live_qwen_topological_certificate_transfer.json`.
Raw model responses and API keys were not stored.