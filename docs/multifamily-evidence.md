# Sealed multi-family evidence

## Background

The arithmetic experiments establish an evidence policy for one narrow
representation. That is not enough: a useful cognitive primitive must survive
a change from numbers to lists, strings, and structured summaries.

`FamilyVersionSpace` keeps one typed hypothesis set per family. The family
rules are explicit local reference programs, so the test can separate the
evidence policy from arbitrary code execution.

## Families

The mechanism test uses three families:

- `list_order`: identity, reverse, ascending sort, descending sort;
- `string_transform`: identity, reverse, character sort;
- `numeric_summary`: max, min, first, last.

The initial demonstrations are chosen to be aliased: sorted lists, palindromic
strings, and equal-valued numeric lists leave multiple rules alive. Active
probes use non-aliased values and are selected by expected survivor count.

## Policy

The same three-way policy is reused:

```text
answer  = all surviving rules agree
ask     = a safe family probe splits the rules
abstain = the family is unknown or no observable probe exists
```

No model-supplied probe is trusted directly. A probe must still be the one
selected by the current local hypothesis space when it is applied.

## Verification

The tests cover list sorting, string reversal, unknown families, and stale
probe rejection. The next live runner uses native API tool calls for the
family traces, verifies outputs locally, and charges passive and active arms
the same branch-specific call budget.

## Limitations

These three families are still hand-designed and small. The next experiment
must use a controlled API quota, independent sealed seeds, and record
availability separately from capability. Success here would show transfer of
the evidence mechanism across representations, not general intelligence.