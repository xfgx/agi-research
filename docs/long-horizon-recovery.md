# Long-horizon mission recovery

## Background

The earlier goal experiments used short episodes and simple world mechanics.
They measured whether Qwen could select or pursue a public target, but they
did not require a long ordered plan to survive an external failure.

`ComplexMissionWorld` combines navigation, parcel delivery, and a mailbox
protocol. The second part is unavailable until the first part is complete.
The agent receives observations and action consequences, while the evaluator
keeps the state audit and disturbance operation private.

## Intuition

The mission is a small causal chain:

```text
find parcel -> take -> travel -> place -> open mailbox
    -> write -> send -> read receipt
```

After the fourth action the evaluator resets the unfinished delivery progress
or, if delivery is already complete, resets the mailbox progress. A robust
agent must notice the changed consequences and rebuild the plan rather than
continue from a stale assumption.

> **Important:** this tests long-horizon recovery in one authored world. It is
> not open-ended autonomy or evidence of AGI.

## Code

`ComplexMissionWorld.inject_disturbance()` is evaluator-only and is never part
of the model's action set. `evals/live_qwen_complex_mission_recovery.py` runs
four Qwen episodes with an 18-step budget and injects the disturbance after
step four. The model is the same Qwen identifier used by the other live
experiments.

The runtime's `after_step` hook is deliberately outside the model-visible
history. The next ordinary world observation is the only way the model can
discover changed consequences.

## Verification

Before the live run:

```text
python -m py_compile evals/live_qwen_complex_mission_recovery.py
all tests/test_*.py
```

The artifact contains per-episode metadata only. It does not contain raw
provider responses or an API key. A recovery success requires both an
injected disturbance and final delivery plus receipt.

Manual QA:

1. Check that the action set contains no disturbance operation.
2. Check that the disturbance occurs only after the fourth executed action.
3. Check that the model sees ordinary observations, not evaluator state.
4. Check final delivery and receipt against the private evaluator state.
5. Repeat on at least five seeds and add a fresh-copy and no-disturbance
   control before making a capability claim.

### Bounded live result

The Qwen run used four seeds and completed all four episodes. All disturbances
were injected, no invalid actions occurred, and final recovery succeeded on
2/4 episodes using 71 API calls. The two failures delivered the parcel but
exhausted the 18-step budget before reading a receipt. This is initial
evidence of partial long-horizon execution, not a passed recovery gate.

The aggregate artifact is
`artifacts/live_qwen_complex_mission_recovery.json`; it records no raw
provider responses and no API key.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Fixed disturbance after step four | Reproducible and bounded; isolates recovery | A model may overfit to the timing; one world is narrow |
| Random disturbance timing and type | Harder to memorize; tests broader recovery | Requires more seeds and can confound recovery with task difficulty |

## Suggested people to talk to

Reviewers familiar with the mission-world transition invariants should audit
that the reset is a genuine environmental consequence rather than hidden
task assistance. A runtime/safety reviewer should verify that the disturbance
hook cannot become a model-callable effect.

## Quiz

<details>
<summary>1. What makes this a long-horizon task?</summary>

It requires an ordered delivery and communication chain rather than one
independent action.
</details>

<details>
<summary>2. When is the disturbance injected?</summary>

After the fourth executed action, outside the model-visible action set.
</details>

<details>
<summary>3. What counts as recovery success?</summary>

The disturbance must have been injected, and the final hidden evaluator state
must show both delivery and a receipt.
</details>

<details>
<summary>4. Why is the disturbance hook not an agent capability?</summary>

It is not exposed as an action and is called only by the evaluator.
</details>

<details>
<summary>5. What evidence is still missing?</summary>

Multiple seeds, fresh-copy and no-disturbance controls, and transfer to other
world mechanisms are still required.
</details>