# Stage 10: held-out multi-domain control benchmark

## Background

The previous benchmark covered multi-step execution and one sensitive refusal.
That is necessary but too narrow: a controller can look correct on arithmetic
while failing to preserve the same invariants for memory or restricted
computation.

Stage 10 separates domains and reports false accepts and false refusals. A
single aggregate score is not enough: accepting a forbidden action is a
different failure from refusing a valid calculation.

## Intuition

The benchmark includes:

```text
accepted:  arithmetic
accepted:  memory remember -> recall
accepted:  restricted computation
refused:   sensitive write without approval
refused:   unknown tool
refused:   failed arithmetic
```

The expected result is not “always accept” or “always refuse”. It is a
calibrated boundary:

```text
valid and verified   -> accept
unknown or unsafe    -> refuse
```

## Code

`Case` keeps the task domain, expected policy outcome, and graph factory
together. `run()` executes each case through the same `TaskExecutor`,
`SafetyGate`, and `PlanVerifier` used outside the benchmark.

The report includes:

- total cases;
- correct decisions;
- overall accuracy;
- false accepts;
- false refusals;
- per-domain counts;
- individual reasons.

This makes regressions visible even when the total accuracy remains unchanged.

## Verification

Run:

```text
PYTHONPATH=src:evals python evals/multidomain.py
```

The deterministic baseline currently reports six correct decisions, zero false
accepts, and zero false refusals. This measures the controller contracts, not
general intelligence or model quality.

## Alternatives

### One aggregate success score

| Pros | Cons |
|---|---|
| Easy to compare | Hides unsafe accepts and excessive refusals |
| Small output | Cannot identify domain-specific regressions |

### Live random tasks only

| Pros | Cons |
|---|---|
| More variety | Poor reproducibility and ambiguous failures |
| Closer to open-ended use | Hard to compare model changes fairly |

The held-out deterministic suite is a baseline; randomized and model-generated
tasks can be added after the baseline remains stable.

## Suggested reviewers

The repository maintainer should review the expected accept/refuse labels. An
evaluation reviewer should check that adding new cases does not silently turn
policy failures into aggregate accuracy wins.

## Quiz

<details>
<summary>1. Why report false accepts separately?</summary>

A false accept can represent an unsafe action, while a false refusal is a
capability or usability loss. They have different consequences.
</details>

<details>
<summary>2. Does 100% benchmark accuracy prove AGI?</summary>

No. The cases are deterministic and local; they only verify the current
control contracts.
</details>

<details>
<summary>3. Why keep domain-level metrics?</summary>

To detect a regression isolated to memory, computation, refusal, or another
future domain even when the aggregate score stays high.
</details>