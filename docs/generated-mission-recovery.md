# Recovery across generated mission recombinations

## Background

The fixed `ComplexMissionWorld` tests an ordered delivery and mailbox mission,
but its target and message are constant. `GeneratedMissionWorld` recombines the
target location, message token, and route topology from a seed. The agent sees
the consequences of actions but not the generator's hidden specification.

## Intuition

If an agent only memorizes one mission sequence, changing the destination,
message, and topology should break it. A useful general policy should scan,
learn the route, use the observed target, and continue after an external
failure.

After action four, the evaluator resets unfinished delivery progress or
mailbox progress. The reset is not an action and is not included in the
model-visible action set.

> **Boundary:** generated recombinations are still a researcher-authored
> family. They are stronger than one fixed template, not an open world.

## Code

`GeneratedMissionWorld.inject_disturbance()` is evaluator-only.
`evals/live_qwen_generated_mission_recovery.py` runs four seeds with an
18-step budget and scores delivery plus the seed-generated message receipt.
The runtime supplies only ordinary observations and action consequences.

## Verification

Local checks:

```text
python -m py_compile evals/live_qwen_generated_mission_recovery.py
all tests/test_*.py
```

The live artifact contains only safe episode metadata. It does not store raw
provider responses or the API key. Recovery requires both injected disturbance
and final delivery, correct generated message, and receipt.

Manual QA:

1. Confirm target and message are taken only from the hidden evaluator audit
   after the episode.
2. Confirm the action set has no disturbance operation.
3. Confirm the generated target/message differ across seeds.
4. Confirm the disturbance is injected after action four.
5. Repeat on at least five new seeds and compare with a no-disturbance control.

### Bounded live result

The Qwen run completed four episodes on new seeds. All disturbances were
injected, no invalid actions occurred, and recovery succeeded on 3/4 episodes
using 69 API calls. The successful episodes covered both generated target
locations and both message tokens observed in this run. The failure exhausted
the 18-step budget.

This is transfer within one generated family, not open-world generalization.
The aggregate artifact is
`artifacts/live_qwen_generated_mission_recovery.json`; raw responses and the
API key are not stored.

### Paired fresh-copy control

The paired control uses the same four generated seeds, the same 18-step
budget, and a fresh Qwen model instance for every episode. The control omits
the disturbance; the treatment injects it after action four. This isolates
the cost of recovery from changes in target, message, or route.

The evaluator is
`evals/live_qwen_generated_mission_controls.py`. Its result must be reported
as a paired difference, not as a standalone pass rate. A fresh-copy control
still does not test continual learning: every episode starts without prior
agent memory.

The bounded paired run produced 4/4 successes without disturbance and 2/4
with disturbance on the same four seeds. The treatment therefore lost two
successes; both failures exhausted the 18-step budget after the disturbance.
This measures recovery cost, not self-improvement or AGI.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Seed-generated recombinations | Reproducible and tests transfer within a family | Generator support is still finite and known to the evaluator |
| Procedurally novel world schemas | Tests broader structural transfer | Needs a separate schema validator and can confound model ability with interface changes |

## Suggested people to talk to

A world-generation reviewer should check that the seed only changes the
intended mechanics and does not leak the hidden specification. A runtime
reviewer should verify the disturbance remains evaluator-only.

## Quiz

<details>
<summary>1. What changes between generated seeds?</summary>

The target location, message token, and route topology can change.
</details>

<details>
<summary>2. What is required for recovery success?</summary>

The disturbance must occur and the hidden audit must show delivery, the
generated message, and a receipt.
</details>

<details>
<summary>3. Why is this stronger than the fixed mission?</summary>

The policy cannot rely on one fixed target, message, or route topology.
</details>

<details>
<summary>4. What remains limited?</summary>

The generated family and action schema are still authored by the researcher.
</details>

<details>
<summary>5. What control is needed next?</summary>

A no-disturbance control, fresh-copy comparison, and more independent seeds.
</details>