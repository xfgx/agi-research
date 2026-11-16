# Latent affordance inference

## Background

The preceding hold-out test disclosed every task's protocol in `inspect`. Qwen
had to adapt to new names, but it could still copy the correct protocol from
the observation. This experiment removes that shortcut while keeping the
world and action runtime executable.

The environment publishes task ids, labels, prerequisites, and candidate
affordances `invoke_a` through `invoke_d`, but explicitly withholds the mapping
from tasks to affordances. An action with the wrong affordance returns a
consequence saying that it did not match; a correct action completes the task
only when prerequisites are satisfied. The mapping is generated independently
for each seed.

> **What this tests:** bounded active affordance learning from consequences.
> **What it does not test:** invention of a new action primitive or open-world
> AGI. The candidate action set is still supplied by the environment.

## Intuition

Earlier:

```text
task-2 -> protocol: reconcile
```

Now:

```text
task-2 -> affordance: unknown_until_tested
candidates: invoke_a, invoke_b, invoke_c, invoke_d
```

Qwen must choose a candidate, observe whether it matches, remember the result,
and reuse that mapping when the same affordance appears on another task. A
wrong trial is not silently repaired by the evaluator; it consumes a real
bounded step and is recorded as evidence.

## Code

`src/latent_affordance_world.py` adds:

- seed-generated dependency graphs across four graph families;
- hidden per-seed task-to-affordance mappings;
- public candidate affordances without the mapping;
- fail-closed rejection of unknown tasks, wrong affordances, duplicates, and
  missing prerequisites;
- evaluator-only counters for trials and wrong-affordance attempts.

`evals/live_qwen_latent_affordances.py` uses the unchanged Qwen action adapter
and calls only `inspect` plus the four candidate actions. There is no
per-task mapping in the runtime and no direct hidden-state observation.

## Verification

Targeted local tests passed:

- the mapping is absent from the public observation;
- candidate affordances are public but each task reports
  `unknown_until_tested`;
- wrong affordances are rejected without world mutation;
- a generic topological executor can complete all generated graphs when given
  the mapping by the evaluator, validating the world independently of Qwen.

### Live Qwen result

A bounded Adaption run used only `stack:qwen3-5-397b-1` on seeds `500, 501, 503,
504`:

| Seed | Family | Nodes | Edges | Affordance trials | Wrong trials | API calls | Result |
|---:|---|---:|---:|---:|---:|---:|---|
| 500 | staggered | 8 | 7 | 11 | 3 | 13 | success |
| 501 | late_join | 8 | 8 | 21 | 13 | 23 | success |
| 503 | layered | 6 | 6 | 14 | 8 | 16 | success |
| 504 | staggered | 8 | 6 | 16 | 8 | 18 | success |

Aggregate: **4/4 success**, 70 live API calls, 62 affordance trials, 32 wrong
affordance trials, zero invalid actions, zero step-budget exhaustion, and
four clean stops. The wrong trials are important: the agent did not merely
copy a disclosed mapping; it explored the candidate action set and recovered
the hidden mapping from consequences.

This remains bounded evidence. Candidate affordances, task labels, and graph
structure are still designed by the experiment. It is evidence for interactive
affordance inference, not a claim that AGI has been created.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Disclose the mapping in `inspect` | Fast and deterministic | Does not measure affordance inference |
| Give the model a hidden evaluator score | Could provide a stronger learning signal | Leaks truth and violates the consequence-only contract |
| Opaque candidates plus rejection consequences | Measures active discovery while preserving a simple effect boundary | Candidate set remains finite and trial cost can dominate |

## Suggested people to talk to

A useful review needs expertise in active learning, tool-use agents, and
partially observable control. In particular, a reviewer should check that the
rejection consequence does not accidentally reveal the hidden affordance in a
single privileged field.

## Quiz

<details>
<summary>1. What information is hidden?</summary>

**Correct:** the mapping from each task to its required candidate affordance.
The list of candidates and task dependencies remains public.
</details>

<details>
<summary>2. Why count wrong trials?</summary>

**Correct:** they show that success required interaction with consequences and
incurred bounded exploration cost, rather than copying a disclosed mapping.
</details>

<details>
<summary>3. Why does a wrong trial not count as an invalid action?</summary>

**Correct:** it is an allowed candidate action with an observable rejected
effect. It is an experiment, not a malformed or unauthorized action.
</details>

<details>
<summary>4. What would falsify the claimed affordance-learning result?</summary>

**Correct:** if the public observation contained the mapping, if the runtime
silently repaired wrong actions, or if success could occur without matching the
hidden mapping.
</details>

<details>
<summary>5. What is the next stronger barrier?</summary>

**Correct:** hold out not just the mapping but the action set itself, requiring
the agent to propose and safely validate a new operation from observations;
that must be paired with strict abstention when the current action vocabulary
is insufficient.
</details>
