# Stage 26 — vertical agent episode

## Background

Stage 25 introduced a generic executable loop. Stage 26 connects it to the
existing components that make the repository an agent rather than a collection
of isolated gates:

```text
model planner -> TaskGraph -> SafetyGate -> real Tool -> PlanVerifier
              -> EpisodicStore -> semantic Memory
```

The planner remains non-authoritative. `TaskExecutor` decides whether a tool
may run, `PlanVerifier` decides whether the graph succeeded, and only verified
episodes become searchable verified context or semantic facts.

## Code

`src/agent_task_runtime.py` is the vertical bridge. For a goal it:

1. retrieves only verified related episodes;
2. gives their goal summaries to the model as context;
3. parses the model proposal through `ModelPlanner`;
4. executes the graph through `TaskExecutor`, `SafetyGate`, and real tools;
5. writes semantic memory only after accepted verification.

`evals/vertical_runtime.py` uses the repository's calculator and write-note
Tools. The model is deterministic in the smoke test so the integration can be
checked without network access or an API key.

## Verification

```text
python evals/vertical_runtime.py
python -m compileall -q src evals tests
```

The local vertical episode verifies that two calculator episodes complete and
the second sees one verified prior episode. A sensitive write-note proposal is
denied before its effect and is not stored as a verified episode or semantic
fact.

## Limits and next step

This is now an executable task-level agent path, but the smoke model and task
are deterministic. It does not prove planning quality, grounding, autonomy, or
AGI. The next meaningful step is a bounded model-backed run through this same
path, with real tool traces, explicit cost/latency accounting, and held-out
verification rather than a separate live benchmark.

## Bounded live verification

The same vertical path was then exercised against `stack:deepseek-v4-flash-1`
through the Adaption Responses API. The first text-only attempt used two calls
and both proposals were rejected by the strict planner schema. That was a
transport/schema failure, not a successful task.

The transport was changed to a native `submit_plan` function call with a strict
JSON schema. A second bounded run used two calls:

- API calls: `2`;
- completed and accepted episodes: `2/2`;
- second-call verified-context hits: `1`;
- verified episodes: `2`;
- unavailable calls: `0`;
- reported cost: approximately `$0.00005389`;
- last-call latency: approximately `918 ms`;
- raw responses and credentials: not persisted.

This is a smoke-sized live result, not a claim of planning competence or AGI.
It demonstrates that the model-backed proposal path can enter the same
planner → tool → verifier → episodic/semantic-memory path as the offline
runtime.
