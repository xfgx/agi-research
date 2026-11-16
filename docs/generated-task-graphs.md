# Seed-generated task graphs

## Background

The earlier generated-mission evaluation varied the target, message, and route,
but kept one delivery-then-mail dependency skeleton. That is a useful transfer
check, yet it cannot tell us whether the agent can follow a new dependency
structure. A model can succeed by reusing the same implicit script.

This change keeps the executable Qwen action runtime unchanged and changes the
world instead. Each seed samples a directed acyclic graph (DAG) over public task
labels. The graph has multiple roots, convergence points, and a seed-dependent
number of nodes and edges. The agent discovers the graph through an ordinary
`inspect` consequence and completes nodes with the generic `complete` action.

> **Important boundary:** the graph generator is still a finite experiment. It
> creates new dependency structures, not an open-ended world or AGI.

## Intuition

A fixed mission is like asking a person to repeat a recipe with different
ingredients. A generated DAG is closer to handing them a new project plan:

```text
task-2 ─┐
        ├─ task-6 ── task-8
 task-4 ┘

 task-1 ────────────┘
```

The agent cannot complete `task-6` until both parents are complete, and it
cannot finish until all sinks are done. The world, not the evaluator, rejects
premature actions and reports missing prerequisites. Success therefore requires
reading the current public graph and constructing a valid execution order.

## Code

`src/generated_graph_world.py` contains three pieces:

1. `GeneratedGraphSpec` records the sampled nodes and edges and exposes shape
   statistics (`roots`, `joins`, and maximum fan-in).
2. `_sample_spec(seed)` samples a topological order and prerequisite edges from
   one of three graph families: `dual_branch`, `wide_frontier`, or
   `staggered_merge`. Edges only point from earlier to later positions, so the
   result is acyclic. A final convergence edge is added if a sampled graph
   would otherwise have no join.
3. `GeneratedGraphWorld.step()` exposes only `inspect` and `complete`. The
   hidden completed set is used only by the evaluator. A completion is accepted
   only when every prerequisite is already complete.

The live evaluation in `evals/live_qwen_generated_graphs.py` uses
`stack:qwen3-5-397b-1`, the existing `QwenActionModel`, and a bounded 14-step
budget per seed. No graph-specific compiler mapping or special planner is
added; the model receives the generic action contract and public observations.

## Verification

Offline checks performed:

```text
PYTHONPATH=src python -m py_compile \
  src/generated_graph_world.py \
  evals/live_qwen_generated_graphs.py \
  tests/test_generated_graph_world.py

PYTHONPATH=src python tests/run_direct.py
```

The targeted graph tests verify that:

- the selected seeds produce different edge sets and graph shapes;
- at least one convergence point exists in every generated graph;
- completing a node before its prerequisites is rejected;
- every graph can be completed by a generic topological executor without a
  mission-specific mapping.

The full direct runner includes older tests that require pytest fixtures or
have pre-existing environment-sensitive failures; those are reported
separately and are not attributed to this change. The targeted graph tests
passed.

The bounded live Qwen command is:

```text
ADAPTION_API_KEY=... \
PYTHONPATH=src python evals/live_qwen_generated_graphs.py
```

A bounded live run was then executed with `stack:qwen3-5-397b-1` through the
Adaption Responses API. Across seeds `171, 183, 195, 207`, Qwen completed all
four generated graphs:

| Seed | Family | Nodes | Edges | Joins | API calls | Steps | Result |
|---:|---|---:|---:|---:|---:|---:|---|
| 171 | staggered_merge | 8 | 6 | 1 | 10 | 9 | success |
| 183 | dual_branch | 7 | 7 | 2 | 10 | 9 | success |
| 195 | staggered_merge | 8 | 6 | 1 | 10 | 9 | success |
| 207 | staggered_merge | 9 | 7 | 1 | 11 | 10 | success |

Aggregate: **4/4 success**, 41 API calls, zero invalid actions, zero step-budget
exhaustions, and all four runs stopped after the model observed completion.
Raw responses and the API key were not persisted. This is evidence of Qwen
following several generated dependency graphs through the same generic action
runtime; it is not evidence of AGI. The family is still finite and synthetic,
and three seeds share the same broad family label, so broader graph diversity
and ablations remain necessary.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Keep the fixed mission and add more parameter values | Cheap and easy to compare with the existing result | Does not test new dependency structures; can reward memorized scripts |
| Generate a textual plan and verify it offline before execution | Can explore larger graphs cheaply | Removes the agent from the causal loop and does not test action-by-action recovery |
| Generate and execute the DAG in the persistent world | Tests discovery, ordering, rejection, recovery, and stopping in one runtime | Still bounded and synthetic; requires live model budget and broader seeds |

## Suggested people to talk to

No contributor attribution was available in the local snapshot for this change.
The relevant review expertise is a researcher in sequential decision-making or
planning under partial observability, plus an engineer familiar with the
Adaption tool-call contract.

## Quiz

<details>
<summary>1. What changed relative to the previous generated mission?</summary>

**Correct:** the dependency graph itself is sampled from the seed. Only changing
routes or messages would preserve the old task skeleton.

- Changing only the target is insufficient because the ordering constraints
  remain identical.
- Changing the model would confound the experiment rather than test graph
  transfer.
</details>

<details>
<summary>2. Why does the world reject a premature completion?</summary>

**Correct:** the runtime must enforce prerequisites at the effect boundary;
otherwise a model could appear to solve a graph without following its
structure.

- The evaluator must not silently reorder actions.
- The model still receives the missing-prerequisite observation and may recover.
</details>

<details>
<summary>3. Why is `inspect` not a hidden-state leak?</summary>

**Correct:** it returns the public task board that the environment makes
available to the agent; it does not expose the private completed-set object or
the evaluator's success flag.

- The audit state is read only after the episode for measurement.
- The agent sees consequences and public task metadata, not evaluator truth.
</details>

<details>
<summary>4. What would count as a real live transfer result?</summary>

**Correct:** Qwen completes multiple previously unseen graph shapes with the
same generic action runtime, while invalid actions, budget exhaustion, and
premature stops are reported separately.

- Offline topological execution validates the environment, not model ability.
- A single successful graph is insufficient for a capability claim.
</details>

<details>
<summary>5. Why is this still not AGI?</summary>

**Correct:** the graph vocabulary, observation format, action set, and bounded
world generator are designed in advance. The experiment measures a concrete
planning capability, not open-ended general intelligence.

- Different seeds provide structural variation but do not create an open world.
- Success here would be evidence about transfer across DAGs, not proof of AGI.
</details>
