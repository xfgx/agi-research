# Recovery in opaque affordance graphs

## Background

The mission worlds expose meaningful action names such as `travel` and
`write_message`. `LatentAffordanceWorld` removes that convenience. It
publishes a dependency graph and candidate operations, but the operation that
completes each task is hidden and must be inferred from consequences.

This is a different mechanism from route-and-mailbox missions: it combines
latent action semantics with branching and joining prerequisites.

## Intuition

The agent must first inspect the graph, test affordances, remember which
candidate worked for each task, and respect prerequisites. At step ten, the
evaluator removes one completed task from the hidden state. The agent must
revisit the graph and complete the missing task without receiving an
evaluator message.

The paired control runs a fresh Qwen instance on the same seed without the
disturbance. The treatment uses the same budget and injects the reset.

> **Boundary:** this is still a generated family with a researcher-authored
> action schema. It measures recovery under latent affordances, not AGI.

## Code

`LatentAffordanceWorld.inject_disturbance()` is evaluator-only and removes one
completed task from private state. It is not present in `ACTIONS`.
`evals/live_qwen_latent_affordance_controls.py` runs four seeds in each
condition with a 30-step budget and records aggregate-safe episode metadata.

## Verification

Local checks:

```text
python -m py_compile evals/live_qwen_latent_affordance_controls.py
all tests/test_*.py
```

Recovery success requires all generated tasks to be completed after the
disturbance. The artifact stores no raw model responses and no API key.
The control and treatment use fresh model instances, identical seeds, and
identical step budgets.

The bounded Qwen run completed 4/4 episodes in both conditions. The
no-disturbance control used 79 API calls; the task-reset treatment used 84.
All four treatment disturbances were injected. The generated graphs covered
the `staggered`, `late_join`, and `layered` families with 6–8 nodes, and the
model made observable wrong-affordance trials before completing the graphs.
This is second-mechanism recovery evidence, not an AGI result.

Manual QA:

1. Confirm `inspect` does not reveal the affordance mapping.
2. Confirm the disturbance is not an allowed action.
3. Confirm the same generated graph is used in both paired conditions.
4. Compare completed-task counts and wrong-affordance trials.
5. Repeat on at least five new seeds before making a transfer claim.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Reset one completed task | Bounded and directly tests memory/recovery | A single reset may be easier than a structural graph change |
| Change an affordance mapping mid-episode | Tests relearning under nonstationarity | Conflates recovery with discovering a new action semantics |

## Suggested people to talk to

A graph-generation reviewer should inspect that prerequisites and affordance
mapping remain hidden from the model. A runtime reviewer should verify that
the evaluator reset cannot be invoked by model-authored actions.

## Quiz

<details>
<summary>1. What must the agent infer?</summary>

It must infer which opaque candidate affordance completes each task and
respect the task prerequisites.
</details>

<details>
<summary>2. What does the disturbance change?</summary>

It removes one completed task from the evaluator's private state.
</details>

<details>
<summary>3. What is the paired control?</summary>

A fresh Qwen instance runs the same generated graph and budget without the
disturbance.
</details>

<details>
<summary>4. Why is this a different mechanism from mailbox recovery?</summary>

The action semantics are latent and the task graph has opaque affordances,
branching, and joins.
</details>

<details>
<summary>5. What remains unproven?</summary>

Open-world transfer, continual learning, and AGI remain unproven.
</details>