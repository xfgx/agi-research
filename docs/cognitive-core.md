# Typed cognitive core: plan, verify, remember

## Background

The earlier stages provide a model-driven controller, a fail-closed safety
gate, a critic, semantic facts, and a skill cache. Those pieces are useful but
they leave an important boundary implicit: a plan is still mostly text, an
episode is a loose list of events, and a learned consequence can be reused
without a provenance flag.

General agents need a sharper separation:

```text
goal -> typed plan -> guarded execution -> verified outcome -> episode
```

The new slice does not claim to solve planning or world modelling in general.
It makes their contracts explicit so later model-backed implementations can be
tested against them.

## Intuition

Consider a two-step task:

```text
1. search for documents
2. summarize the returned documents
```

The second step depends on the first. A flat list does not say that clearly.
`TaskGraph` stores the dependency and rejects cycles or missing references
before execution.

Now consider a side-effecting step such as sending mail. A successful tool
response is not enough: the result must also carry explicit approval. The
`PlanVerifier` therefore accepts a completed plan only when every step
succeeded and every sensitive step is approved.

Finally, a world model should not guess what an unknown action will do. The
first implementation records only verified exact action/outcome pairs and
abstains for unknown or conflicting evidence.

> **Key invariant:** absence of an observed consequence is not evidence that
> the consequence is safe or known.

## Code

### `TaskGraph`

`TaskGraph` is an immutable collection of typed `TaskStep` values. Construction
checks unique IDs, dependency references, self-dependencies, and cycles. Its
topological order is deterministic, which makes replay and tests stable.

### `PlanVerifier`

`PlanVerifier.verify` consumes `StepResult` values and checks:

- every planned step has exactly one result;
- every result succeeded;
- every dependency is present;
- every sensitive step has `approved=True`.

It returns a structured `Verification` rather than raising on an ordinary
failed plan, so callers can escalate or ask a human.

### `EpisodicStore`

`Episode` joins a goal, its typed graph, step results, a verification flag, and
provenance labels. Search defaults to verified episodes only. This prevents an
incomplete or failed run from silently becoming a trusted precedent.

### `ExactOutcomeModel`

The initial world-model slice uses canonical JSON signatures for `(action,
args)`. It learns only explicitly verified results. If later verified evidence
conflicts with an existing result, the entry is removed and future prediction
abstains instead of choosing the most recent value.

## Verification

The offline suite checks:

1. deterministic dependency ordering;
2. rejection of cyclic plans;
3. approval requirements for sensitive steps;
4. verified-only episodic retrieval;
5. exact-match world-model prediction;
6. conflict invalidation and abstention.

Run:

```text
PYTHONPATH=src python -m py_compile src/*.py
PYTHONPATH=src python - <<'PY'
import runpy
for name in (
    "test_version_space.py",
    "test_prior_budget.py",
    "test_program_ir.py",
    "test_numeric_coverage.py",
    "test_cognitive_core.py",
):
    ns = runpy.run_path("tests/" + name)
    for value in ns.values():
        if callable(value) and getattr(value, "__name__", "").startswith("test_"):
            value()
PY
```

Manual QA should construct a graph with a sensitive step, omit approval, and
confirm that verification rejects it. Then add approval and confirm acceptance.
For the outcome model, observe one verified result, query an unknown action,
then submit conflicting evidence and confirm that the model abstains.

## Alternatives

### Free-form plan text

| Pros | Cons |
|---|---|
| Fast to prototype with a language model | Dependencies, approvals, and provenance are implicit |
| Flexible for new task types | Hard to validate and replay safely |

### Typed graph in a database

| Pros | Cons |
|---|---|
| Durable queries and cross-process sharing | More infrastructure and migration surface |
| Better for large-scale episodes | Too heavy for the offline research harness |

The in-memory typed graph is the smallest implementation that makes the safety
and verification contracts executable.

## Suggested people to talk to

The repository maintainer should review the boundary between `Agent`,
`SafetyGate`, and `PlanVerifier`, especially before connecting a model-generated
plan to real side effects. A second reviewer familiar with evaluation design
should check that verified episodes are not accidentally treated as evidence
for unsupported generalization.

## Quiz

<details>
<summary>1. What makes a task graph safer than a list of actions?</summary>

It records dependencies and rejects missing references or cycles before
execution. The correct answer is not “the graph uses an LLM”; the graph is
valuable precisely because its invariants are deterministic.
</details>

<details>
<summary>2. Is a successful result sufficient for a sensitive step?</summary>

No. The result must also carry explicit approval. This keeps tool output
separate from authorization.
</details>

<details>
<summary>3. What happens after conflicting verified world-model evidence?</summary>

The exact entry is invalidated and future prediction abstains. Replacing the
old value silently would hide an unresolved contradiction.
</details>

<details>
<summary>4. Why does episodic search default to verified episodes?</summary>

Because failed or incomplete episodes should not become trusted precedents just
because their text overlaps with a new goal.
</details>

<details>
<summary>5. Does this implementation provide general planning?</summary>

No. It provides typed contracts and a verifier. A future planner may propose
graphs, but the graph and verifier remain the deterministic boundary.
</details>