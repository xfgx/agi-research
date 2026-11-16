# Stage 29 — fixed versus adaptive deliberation

## Background

Stage 28 imported one useful idea from the archived Cortex Lab simulator:
spend additional search only when the current proposal is unresolved. That
idea is only meaningful if it beats a fixed-budget policy under a declared
comparison. Stage 29 adds a fixed-budget baseline rather than assuming that
adaptive retries are automatically cheaper or more accurate.

The comparison is intentionally small and bounded. Both policies use the same
model, task set, tool allowlist, safety gate, and executable verifier. The
fixed policy makes one proposal with budget 2. The adaptive policy starts with
budget 1 and may retry once at budget 2. They share a maximum budget ceiling,
but not necessarily the same realized number of API calls or tokens.

## Intuition

Adaptive deliberation should save work on easy tasks and reserve a second call
for unresolved tasks. But a smaller reasoning hint does not guarantee fewer
tokens, and a stochastic model can produce different response lengths. The
experiment therefore reports cost and latency instead of inferring them from
budget labels.

<callout icon="🧪" color="blue_bg">
This is a pilot comparison, not a capability claim. Equal task sets and equal
maximum budgets do not make two stochastic API runs statistically equivalent.
The result must be repeated with preregistered seeds/tasks and a cost ceiling.
</callout>

## Code

`FixedBudgetDeliberator` provides the baseline. It sends one proposal with a
fixed budget and routes it through the unchanged runtime. `AdaptiveDeliberator`
uses the geometric schedule `(1, 2)` and stops at the first verified success.
Both policies keep separate episodic and semantic stores so one policy cannot
benefit from the other's memory.

The comparison runner reports:

- accepted and abstained goals;
- attempts and budgets per goal;
- unavailable calls;
- verified episode counts;
- semantic fact counts;
- API calls, cost, and latency.

## Verification

Local checks passed for the fixed baseline and the existing adaptive controller.
The live run used `stack:deepseek-v4-flash-1` and three safe goals:

| Policy | Accepted | API calls | Unavailable | Reported cost | Total latency |
|---|---:|---:|---:|---:|---:|
| Fixed budget 2 | 3/3 | 3 | 0 | `$0.0005024934` | `6222 ms` |
| Adaptive 1→2 | 3/3 | 3 | 0 | `$0.0013024379` | `5801 ms` |

All adaptive goals completed on the first budget, so the retry mechanism was
not exercised in this run. Both policies produced three verified episodes. The
adaptive policy did not show a quality advantage and was more expensive in this
sample. This is a valid negative result, not evidence against adaptive search
in general: the task set was too easy to create unresolved proposals, and API
response cost was stochastic.

## Alternatives

### Exact cost-matched scheduler

| Pros | Cons |
|---|---|
| Stronger causal comparison of policies | Requires a larger offline trace cache or a token-level quota controller |
| Can compare quality at the same spend | May reject useful retries when a task is genuinely hard |

### Parallel proposal consensus

| Pros | Cons |
|---|---|
| Measures disagreement directly | More expensive and not independent when the same model is sampled |
| Can expose unstable plans | Consensus is not a correctness proof |

## Suggested people to talk to

- The owner of the live evaluation runner should review whether provider cost
  fields are comparable across calls and models.
- The owner of the verifier should review whether the task set is capable of
  producing an unresolved proposal without weakening safety.

## Quiz

<toggle heading="h3">1. Why is the comparison not exactly cost-matched?</toggle>

The policies share a maximum budget ceiling, but adaptive may use one or two
calls while fixed uses one. Real token usage is also stochastic.

<toggle heading="h3">2. What happened in the live pilot?</toggle>

Both policies accepted all three goals. Adaptive used no retry and cost more in
this sample, so no adaptive advantage was demonstrated.

<toggle heading="h3">3. Why are the memory stores separate?</toggle>

To prevent one policy from receiving facts or verified episodes created by the
other policy.

<toggle heading="h3">4. What would make the next experiment stronger?</toggle>

Use a preregistered held-out suite with deliberately ambiguous proposals,
repeat across seeds/models, and enforce an equal realized cost ceiling.

<toggle heading="h3">5. What does a larger budget never grant?</toggle>

It never grants new tools, authorization, permission to change the goal, or a
way around the executor and verifier.
