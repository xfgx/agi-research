# Stage 9: verifier-constrained plan repair

## Background

The model planner can now propose a valid typed graph, but a valid graph can
still fail during execution: a calculator expression may divide by zero, a
dependency may be unavailable, or a tool may reject its arguments.

Letting the model freely retry would create an unbounded loop and could turn a
verifier failure into an authority escalation. Stage 9 makes repair a bounded
proposal operation.

## Intuition

```text
plan -> execute -> verifier rejects
                    |
                    v
          model sees structured failure
                    |
                    v
          strict parser validates repair
                    |
                    v
          executor tries again (bounded)
```

The model never receives authority from a failure. It must still satisfy the
same goal, schema, tool allowlist, dependency rules, and SafetyGate.

## Code

`ModelPlanRepairer` serializes the previous graph and verifier reason, then
passes the model's response through `ModelPlanner.parse_proposal`. This reuses
the exact parser and prevents repair from becoming a weaker path.

`RepairLoop`:

- records every attempt;
- stores failed episodes as `verified=False`;
- retries only up to `max_repairs`;
- stops immediately on successful verification;
- stops if the repair is malformed or untrusted.

The default bound is two repairs.

## Verification

Tests cover:

1. recovery from a division-by-zero plan;
2. rejection of a repaired unknown tool;
3. hard termination after the retry bound;
4. preservation of failed and verified episode states.

The repair tests use a fixed fake model and never call a network service.

## Alternatives

### Retry the same plan

| Pros | Cons |
|---|---|
| Simple implementation | Repeats deterministic failures |
| No extra model call | Cannot use verifier feedback |

### Allow unrestricted replanning

| Pros | Cons |
|---|---|
| Higher chance of recovery | Can loop indefinitely |
| More flexible | Weakens auditability and cost bounds |

The bounded repair loop keeps recovery useful without making failure an
unbounded source of autonomy.

## Suggested reviewers

The repository maintainer should review episode IDs and retry accounting. A
safety reviewer should verify that repair never changes tool sensitivity or
bypasses approval.

## Quiz

<details>
<summary>1. Can repair change the requested goal?</summary>

No. The repaired plan must use the exact original goal.
</details>

<details>
<summary>2. What happens to a failed first attempt?</summary>

It is stored as an unverified episode and cannot enter verified retrieval.
</details>

<details>
<summary>3. What stops an endless repair loop?</summary>

The explicit `max_repairs` bound, plus immediate termination on malformed
repair output.
</details>