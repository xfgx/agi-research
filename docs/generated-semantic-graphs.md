# Seed-generated semantic task graphs

## Background

The previous graph experiment varied dependency edges but represented every node
as the same `complete(task_id)` operation. That measured structural planning,
but a policy could ignore the meaning of a node and merely topologically sort
identifiers.

This extension generates both the graph and the node protocol. Nodes can be
`observe`, `collect`, `transform`, `compose`, `write`, `send`, `compare`,
`confirm`, or `archive`. Each node declares an action (`check` or `perform`),
an exact public argument hint, an expected output, and prerequisites. The
world enforces all of those fields at the effect boundary.

> **Boundary:** this is still a finite synthetic environment. It tests whether
> Qwen can combine dependency planning with public typed task semantics; it is
> not an open-world autonomy result or an AGI claim.

## Intuition

A structural DAG asks only: “Which identifier is ready?” A semantic DAG asks a
richer question: “Which operation is ready, which protocol does it use, and
what argument does that protocol require?” For example:

```text
check task-0|route
        │
perform task-2|sample ── perform task-5|packet
        │                         │
check task-6|receipt ◄──── perform task-4|report
```

The agent must inspect the graph, choose `check` versus `perform`, reproduce the
exact public argument hint, and respect the dependency edges. Wrong action,
wrong argument, duplicate completion, or missing prerequisite is rejected by
the world rather than repaired by the evaluator.

## Code

`src/generated_semantic_graph_world.py` adds:

1. a semantic template vocabulary with different operation kinds and public
   outputs;
2. seed-based selection of a mixed semantic task set;
3. four graph families with different branching and convergence patterns;
4. semantic prerequisite edges such as collect → transform → compose → send →
   confirm, plus seed-dependent extra edges;
5. generic `inspect`, `perform`, and `check` actions enforced by the world.

The Qwen adapter remains unchanged. `evals/live_qwen_semantic_graphs.py` gives
Qwen only the generic action schema and the public graph observation. There is
no per-kind compiler mapping in the runtime and no hidden success signal in the
prompt.

## Verification

Targeted local checks passed:

```text
PYTHONPATH=src python -m py_compile \
  src/generated_semantic_graph_world.py \
  evals/live_qwen_semantic_graphs.py \
  tests/test_generated_semantic_graph_world.py

# semantic graph tests: all three passed
```

The tests cover graph and semantic diversity, rejection of wrong actions and
arguments, and generic completion across five seeds.

### Live Qwen result

A bounded Adaption run used only `stack:qwen3-5-397b-1` on seeds `300, 301,
303, 304, 313`. These seeds were selected before the run to cover all four
generated graph families:

| Seed | Family | Nodes | Edges | Joins | Semantic kinds | Calls | Result |
|---:|---|---:|---:|---:|---:|---:|---|
| 300 | late_join | 10 | 19 | 7 | 9 | 12 | success |
| 301 | staggered_merge | 8 | 12 | 4 | 7 | 10 | success |
| 303 | braided_branches | 10 | 25 | 7 | 8 | 12 | success |
| 304 | layered_frontier | 9 | 16 | 5 | 7 | 11 | success |
| 313 | layered_frontier | 9 | 16 | 5 | 7 | 11 | success |

Aggregate: **5/5 success**, 56 live API calls, zero invalid actions, zero
step-budget exhaustions, and five clean stops. The key was read only from the
attached secret file; it was not printed, persisted, or included in the
artifact. Raw model responses were not stored.

This is a real model result: Qwen followed five generated graphs covering all
four graph families, seven to nine semantic kinds, and two public action
protocols. It remains bounded evidence, not AGI; all tasks still come from a
finite vocabulary and the semantic contract is publicly disclosed.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Keep one generic `complete` operation | Clean structural-planning measurement | Semantics can be ignored; identifier sorting may suffice |
| Give each semantic task a dedicated tool | Stronger type separation and richer effects | Adds hand-written tool mappings and confounds graph transfer with tool API learning |
| Generic action protocols plus generated semantics | Tests planning, typed action choice, argument fidelity, and dependencies together | Still limited by the generated vocabulary and public task descriptions |

## Suggested people to talk to

The most useful review would come from someone working on tool-use evaluation
and someone working on planning in partially observable environments. The
former can audit whether the public action contract leaks the answer; the
latter can assess whether the generated graphs are genuinely out of distribution
rather than easy topological sorting.

## Quiz

<details>
<summary>1. What new capability does the semantic layer test?</summary>

**Correct:** choosing the declared action and exact argument for heterogeneous
node kinds while respecting prerequisites. A graph-only agent could otherwise
just emit identifiers in topological order.
</details>

<details>
<summary>2. Why are wrong actions rejected by the world?</summary>

**Correct:** the world is the effect boundary. Acceptance must not be inferred
from the model proposal or from an evaluator-side repair.
</details>

<details>
<summary>3. What is held constant in the live comparison?</summary>

**Correct:** the Qwen model adapter and action runtime remain unchanged; the
seed changes graph shape, semantic node set, and public task contracts.
</details>

<details>
<summary>4. What does 5/5 not prove?</summary>

**Correct:** it does not prove open-ended general intelligence. The environment
still supplies a finite vocabulary, explicit task descriptions, and a bounded
DAG generator.
</details>

<details>
<summary>5. What would be the next stronger test?</summary>

**Correct:** hold out semantic combinations and action protocols, add noisy or
ambiguous observations, and compare Qwen with random/topological and
same-budget ablations on new graph families.
</details>
