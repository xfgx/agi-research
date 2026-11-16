# Stage 24 — bounded memory and deliberate conflicts

## Background

A system that learns indefinitely in an unbounded store can hide forgetting,
interference, and resource costs. A system that accepts the latest conflicting
answer can turn disagreement into a false fact. Stage 24 makes both failure
modes explicit.

The skill memory has a fixed capacity and deterministic LRU eviction. Every
skill also has a conflict state. Repeated evidence for the same input with a
different output quarantines the skill; it does not overwrite the old answer.

## Intuition

Two safety rules are tested:

1. **Eviction is abstention.** Once a skill leaves finite memory, a query must
   return `None`, not a recomputed guess from stale state.
2. **Conflict is abstention.** Once evidence disagrees, the skill is not
   usable until a future repair policy explicitly resolves it.

These rules make capacity pressure observable instead of silently converting
it into hallucinated confidence.

## Code

`src/bounded_memory.py` implements:

- capacity-bounded skill storage;
- deterministic least-recently-used eviction;
- per-skill observation history;
- conflict quarantine;
- explicit states: `verified`, `conflicted`, and `absent`.

`evals/bounded_memory_conflicts.py` runs one retained skill, one evicted skill,
and one deliberately contradictory skill.

## Verification

```text
python evals/bounded_memory_conflicts.py
python -m compileall -q src evals tests
```

The local run verified that the retained skill remains usable, the LRU victim
abstains after eviction, and the conflicting skill abstains rather than using
last-write-wins behavior.

## Limits and next gate

This is a small memory-policy test, not a model of human memory or AGI. It does
not yet measure compression, retrieval quality, or recovery from a conflict.
The next gate should add many sequential updates under a fixed budget and
measure retention, interference, retrieval latency, and safe recovery after
conflict review.
