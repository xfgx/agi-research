# Model-backed proposal-only planner

## Background

The earlier planner boundary was deterministic: `StaticPlanner` returned a
prebuilt `TaskGraph`. That is useful for testing, but a real agent needs a
model to propose decompositions for new goals.

The dangerous design is to let the model emit arbitrary tool calls. The model
is a policy component, not an authority. `ModelPlanner` therefore accepts only
a strict JSON plan, validates it against the registered tool catalog, and
returns a `TaskGraph`. It never executes a tool.

## Intuition

The trust boundary is:

```text
model text -> strict JSON -> TaskGraph -> SafetyGate -> Executor
```

The model cannot:

- invent an unregistered tool;
- add an approval field;
- set or clear a tool's sensitivity;
- execute a step while planning;
- change the requested goal.

Sensitivity is copied from the registered `Tool` object. Approval remains a
decision of `SafetyGate`, not of the model.

## Code

`ModelPlanner.propose` sends a compact schema instruction to the model and
accepts either one raw JSON object or one fenced JSON object. Anything else is
rejected.

`_parse` enforces:

- exact top-level fields;
- a matching goal;
- non-empty bounded steps;
- exact step fields;
- valid field types;
- allowlisted tools;
- graph-level dependency and cycle validation.

The resulting graph is passed to `TaskExecutor` from `cognitive_loop.py`.

## Verification

Tests cover:

1. a valid calculator proposal;
2. rejection of model-supplied authority fields;
3. rejection of unknown tools;
4. goal mismatch;
5. malformed non-JSON output.

The planner tests are offline and use a fixed fake model. A separate executor
test is still required before connecting a live model to any non-test tool.

## Alternatives

### Let the model emit direct tool calls

| Pros | Cons |
|---|---|
| Lower latency | Removes the typed validation boundary |
| Minimal code | Model output becomes an effect authority |

### Use a hand-written planner only

| Pros | Cons |
|---|---|
| Deterministic and easy to audit | Cannot propose unseen decompositions |
| Strong failure behavior | Limited task coverage |

The current design combines model flexibility with deterministic validation.

## Suggested reviewers

The repository maintainer should review the model-output parsing and tool
allowlist. A safety reviewer should verify that sensitivity remains sourced from
registered tools and that approval still occurs only in `SafetyGate`.

## Quiz

<details>
<summary>1. Who decides whether a tool is sensitive?</summary>

The registered `Tool` object. The model cannot override it in its JSON output.
</details>

<details>
<summary>2. Does a valid JSON plan execute immediately?</summary>

No. It becomes a `TaskGraph` proposal and must still pass the executor and
SafetyGate.
</details>

<details>
<summary>3. What happens to unknown tools?</summary>

The proposal is rejected before an executor receives it.
</details>