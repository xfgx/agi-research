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

## Stage 27 — typed tools and outcome-aware verification

Stage 26 proved that a model proposal could enter the executable path. Stage
27 closes two gaps exposed by the first multi-goal live run:

1. `args` are now part of the tool contract, not merely an untyped dictionary;
2. a tool call is not enough to establish a successful episode — its output
   must also satisfy the tool's result predicate.

`Tool.validate_args` rejects unexpected fields, wrong types, empty strings, and
bounded-overlength values. The planner applies this check while parsing a model
proposal, and `TaskExecutor` repeats it immediately before the tool runs. The
second check protects static planners and replayed plans as well as live model
output. `Tool.verify_output` then gives each tool a small fail-closed output
predicate. In particular, `recall` returning `unknown` is a failed step rather
than a verified success.

The provider-facing `submit_plan` schema intentionally remains a compatible
wire envelope (`args` is an object). The authoritative per-tool contract is
local and is enforced before execution; this avoids depending on provider
support for a complex conditional JSON schema while preserving the safety
invariant at the trust boundary.

## Verification

Local checks passed:

- strict planner rejection of extra calculator arguments;
- executor rejection of the same malformed static plan;
- remember/recall typed round trip;
- rejection of an unknown recall result;
- Python bytecode compilation for the changed modules.

A bounded live run before the verifier fix exposed the defect: four calls
produced three accepted episodes, including an accepted `recall` whose actual
output was `unknown`. After the fix, the same four-goal suite produced:

- `2/4` accepted and verified calculator episodes;
- `1` planner abstention because the model's returned goal did not exactly
  match the requested memory goal;
- `1` recall abstention because the missing fact failed output verification;
- `0` unavailable calls;
- total reported cost approximately `$0.0030551951`;
- total latency approximately `9932 ms`;
- no external note was written and no raw response or credential was stored.

This demonstrates a stronger invariant — unknown evidence cannot silently
become verified memory — but it is not evidence of general planning ability or
AGI. The next research question is to make task success predicates explicit and
composable for non-trivial tasks, rather than relying on tool-local string
predicates alone.
