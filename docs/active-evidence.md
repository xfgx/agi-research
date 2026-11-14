# Active evidence acquisition

## Background

The VersionSpace gate already refuses to reuse a skill when surviving
hypotheses disagree.  That is safe, but passive: the system can remain stuck
with uncertainty even when a small, harmless experiment would resolve it.

This stage tests a different idea about intelligence: **uncertainty should
sometimes produce a question rather than a guess**.  The question must itself
be inside an approved domain and must have an observable ability to distinguish
the current hypotheses.

## Intuition

After observing `5*5=25` and `9*9=81`, the four slot bindings
`p0*p0`, `p0*p1`, `p1*p0`, and `p1*p1` all survive.  A further equal-operand
example cannot help: every hypothesis gives the same result.  A probe such as
`0*1` creates three possible outcome groups and therefore has information
value.

The selector treats hypotheses as equally likely and chooses the candidate
with the smallest expected number of survivors after its answer.  It then uses
deterministic tie-breakers so replays are reproducible.

> **Key invariant:** if all surviving hypotheses are observationally
> equivalent over the approved probe domain, return no probe.  Do not spend
> evidence to distinguish behavior that the system cannot observe.

## Code

`src/active_evidence.py` partitions the current hypothesis set for each
candidate operand pair.  A candidate is rejected if an operation is undefined
or if all hypotheses predict the same result.  For the remaining candidates it
minimizes:

```text
expected_remaining = sum(group_size²) / total_hypotheses
```

The selected `Probe` contains the task text, possible result partition, and
the expected survivor count.  The answer is still treated as an external
observation: callers feed it back through `VersionSpace.observe` rather than
mutating the hypothesis set directly.

## Verification

The tests verify that:

1. aliased multiplication traces produce a discriminating probe;
2. the selector refuses to chase unobservable commutativity;
3. unknown operators produce no probe;
4. a returned probe can be fed through the normal observation path.

Run:

```text
PYTHONPATH=src python -m pytest tests/test_active_evidence.py tests/test_version_space.py
```

## Limitations

This is not an AGI mechanism by itself.  The hypothesis language is binary
arithmetic, the prior is uniform, and the operand domain is hand-selected.
The next empirical test is whether the same principle reduces model calls and
false admissions on real, held-out task traces without turning the agent into
an unsafe experimenter.