# Stage 28 — adaptive deliberation budget

## Background

The archived workspace contains a visual simulator called Cortex Lab. Its most
portable mechanism is not the neuron rendering: it models deliberation as a
bounded search width, lets a critic spend effort on adversarial checks, and
increases search only when the current path is unresolved. The archive also
contains an important methodological warning: a simulator can produce clean
numbers while measuring only its own handcrafted assumptions.

The existing runtime already has the right authority boundary: a model proposes
a `TaskGraph`, while the planner, safety gate, executor, and verifier decide
what can become trusted state. What it lacked was a policy for deciding when a
failed proposal deserved another attempt and how much additional effort to
allow.

## Intuition

A fixed retry count spends the same effort on every task. That is wasteful when
the first proposal is valid and insufficient when the first proposal is
ambiguous. Stage 28 uses a small geometric schedule:

```text
attempt 1: budget 1
attempt 2: budget 2
attempt 3: budget 4
```

The model sees the budget as a reasoning allowance, never as authority. A
failed attempt remains an unverified episode. The controller stops immediately
when the ordinary verifier accepts a result, and it abstains after the bounded
budget is exhausted.

<callout icon="⚠️" color="yellow_bg">
Increasing deliberation is not a substitute for verification. More search can
only generate another proposal; it cannot approve a tool, change a goal, or
turn an unknown result into evidence.
</callout>

## Code

`src/deliberation.py` adds `AdaptiveDeliberator`:

1. wrap the same model with an attempt number and bounded search budget;
2. run the unchanged `AgentTaskRuntime` with a unique episode ID;
3. stop on a verified accepted result;
4. otherwise increase the budget up to `max_budget`;
5. return abstention with all attempt IDs and budgets when no attempt verifies.

This keeps the executor and safety gate authoritative. The live runner exposes
`LIVE_MAX_ATTEMPTS`, defaults to two attempts, and reports per-goal attempt and
budget metrics alongside cumulative API cost and latency.

## Verification

Offline checks passed:

- a model whose first proposal has an extra argument is rejected at budget 1;
- the same model succeeds at budget 2;
- the controller records `(1, 2)` and stops after the first accepted attempt;
- failed attempts do not create semantic verified memory;
- changed Python modules compile successfully.

A bounded live run used `stack:deepseek-v4-flash-1`, two goals, and at most two
attempts per goal:

- API calls: `2`;
- accepted episodes: `2/2`;
- both goals completed on the first budget, so no retry was needed;
- first goal context hits: `0`, second: `1`;
- unavailable calls: `0`;
- reported cost: approximately `$0.00158675`;
- total latency: approximately `3240 ms`.

The run verifies integration and accounting, not that adaptive retries improve
model capability. The offline controller test is the evidence that the retry
policy itself activates only after rejection.

## Alternatives

### Fixed retries

| Pros | Cons |
|---|---|
| Simpler control flow | Wastes calls on easy tasks and gives no explicit effort signal |
| Easy to compare across runs | Does not express an epistemic response to rejection |

### Parallel independent proposals

| Pros | Cons |
|---|---|
| Can expose disagreement without sequential latency | Costs more API calls and needs a principled independence model |
| Useful for consensus experiments | Consensus alone can repeat a shared model error |

## Suggested people to talk to

- The maintainer of `src/model_planner.py` should review the proposal boundary
  and whether budget hints can change model behavior without weakening schema
  checks.
- The maintainer of `src/cognitive_loop.py` should review the invariant that
  every attempt is verified independently before memory consolidation.

## Quiz

<toggle heading="h3">1. What does the budget authorize?</toggle>

It authorizes only a bounded reasoning allowance in the model prompt. It does
not authorize new tools, sensitive effects, goal changes, or bypasses.

<toggle heading="h3">2. When does the controller stop?</toggle>

It stops immediately after the normal runtime returns an accepted verified
result, rather than spending the remaining retry budget.

<toggle heading="h3">3. What happens to failed attempts?</toggle>

They receive unique episode IDs and remain unverified. They cannot create
semantic verified facts.

<toggle heading="h3">4. Why was the archive's visual simulator not copied wholesale?</toggle>

Its graph and rendering are useful for explanation, but they do not establish
that a real model learned a capability. Only the bounded search-budget policy
was portable to the executable runtime.

<toggle heading="h3">5. What would demonstrate improvement in a future experiment?</toggle>

A preregistered held-out suite should compare fixed effort and adaptive effort
under equal cost ceilings, reporting accepted accuracy, abstentions, retries,
latency, and false accepts. A single successful live run is insufficient.
