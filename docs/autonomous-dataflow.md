# Stage 30 — Autonomous multi-step dataflow

## Background

The earlier runtime already separated model proposals from execution. A model could propose a typed task graph, but the interesting evidence was still mostly single-step: a calculator call, a memory call, or a fixed comparison. That left an important gap between *tool selection* and *agentic execution*: a useful agent must be able to use the result of one action as the input to the next action, while the runtime retains authority over ordering, validation, and effects.

Stage 30 closes that narrow gap without pretending to solve general intelligence. The model still proposes JSON; it does not execute code, access the network, or grant permissions. The local runtime validates the graph, resolves only explicit references, validates the resolved values against the destination tool contract, runs the allowlisted tools, and verifies the final assertion.

> **Definition — verified dataflow:** a step may consume a previous step's textual output only when the graph declares that dependency and the runtime resolves and re-validates the concrete value before execution.

## Intuition

The live task is deliberately small but sequential:

1. calculate `2 + 3`;
2. store the resulting text under `answer`;
3. recall `answer`;
4. assert that the recalled text equals `5`.

The model must propose a four-step graph. The runtime does not trust a free-form claim such as “the answer is 5”; it observes the calculator output, passes that output through the declared memory edge, retrieves it, and asks a separate typed assertion tool to check the final value.

An undeclared edge is rejected. A missing memory value is rejected by the `recall` verifier. A false final assertion is rejected by the `assert_equal` output verifier. This gives the episode a real success condition rather than a self-consistent text response.

## Code

The graph model now recognizes an exact reference object:

```json
{"$ref": "calc"}
```

`TaskGraph` requires every reference target to be both known and present in `depends_on`. `TaskExecutor` resolves references from successful prior outputs only. It then runs the destination tool's normal argument validator on the resolved arguments, so the reference mechanism does not bypass type or length checks.

The new `assert_equal` tool is non-sensitive and deterministic. It returns `assertion passed` only for exact text equality, and its verifier rejects every other output. The live runner exposes the tool to the model and records only aggregate metrics plus the proposed tool sequence; it does not print or persist raw model responses or the API key.

## Verification

### Local regression checks

The local dataflow suite passed:

- four-step calculator → remember → recall → assertion episode;
- undeclared reference rejection;
- failed assertion causing abstention.

The modified Python modules also passed `py_compile`.

### Bounded live checks

The same goal was sent once to each explicitly authorized Adaption model. Each run was bounded to at most two planning attempts; both completed on the first attempt, so the observed API call count was one per model.

| Model | Result | Steps | Tool sequence | API calls | Cost | Latency |
|---|---:|---:|---|---:|---:|---:|
| `stack:deepseek-v4-flash-1` | completed / verified | 4 | calculator → remember → recall → assert_equal | 1 | 0.00054087 | 3325.61 ms |
| `stack:qwen3-5-397b-1` | completed / verified | 4 | calculator → remember → recall → assert_equal | 1 | 0.00251960 | 3770.84 ms |

The live evidence demonstrates that both models independently produced a graph accepted by the local runtime for this task. It does **not** demonstrate general autonomy or AGI: the domain is narrow, the task is short, and the oracle is exact.

### Manual QA

1. Run `PYTHONPATH=src python tests/test_dataflow_runtime.py`.
2. Confirm that the first test ends with `assertion passed` and stores `5` under `answer`.
3. Confirm that the undeclared-reference test raises `TaskGraphError`.
4. Confirm that the wrong-value test is rejected with `step failed: check`.
5. Run `ADAPTION_API_KEY=... python evals/autonomous_episode.py` with a bounded environment and inspect only the aggregate JSON fields.
6. Verify that the live result contains four steps in the expected tool order and `verified_episodes: 1`.

## Alternatives

### Pass full result objects between tools

| Pros | Cons |
|---|---|
| Preserves richer structured context | Expands schemas and trust boundaries; makes output verification more complex |
| Better for typed records and multi-field tasks | More opportunities for parser differentials and ambiguous ownership |

This stage intentionally uses exact textual references first. Structured result objects are a later experiment, not silently mixed into this invariant.

### Let the model emit a single executable program

| Pros | Cons |
|---|---|
| Compact representation for long workflows | Grants a much larger interpretation surface to the model |
| Can express loops and branches naturally | Harder to enforce per-step effects, provenance, and fail-closed validation |

The explicit graph is less expressive, but its control-flow and effect boundaries are inspectable.

## Suggested people to talk to

The next review should include someone familiar with the task-graph invariants and someone familiar with model evaluation. The key questions are whether the graph contract is sufficiently restrictive and whether the live task suite is independent enough to support claims beyond this pilot.

## Quiz

<toggle heading="h3">1. What prevents a reference from bypassing a tool's argument validation?

A. The model is instructed not to use references.

B. The executor resolves the reference first, then runs the destination tool's validator.

C. The API provider rejects all `$ref` objects.

**Answer: B.** The reference is only a transport for a prior output; the concrete value is validated immediately before the tool runs.
</toggle>

<toggle heading="h3">2. What happens when a graph uses `$ref: "calc"` without listing `calc` in `depends_on`?

A. The executor guesses the order.

B. The graph is rejected during validation.

C. The value is treated as an empty string.

**Answer: B.** References are required to be explicit dependencies, which keeps the dataflow auditable and deterministic.
</toggle>

<toggle heading="h3">3. Why does a false `assert_equal` result make the episode abstain?

A. `assert_equal` is sensitive.

B. Its output verifier accepts only `assertion passed`.

C. The model is asked to retry forever.

**Answer: B.** The failed output becomes a failed step, and `PlanVerifier` rejects the episode.
</toggle>

<toggle heading="h3">4. What did the two live runs establish?

A. That the system is AGI.

B. That two authorized models produced accepted four-step proposals for this bounded task.

C. That the model can safely execute arbitrary code.

**Answer: B.** The result is meaningful integration evidence, but it is narrow and does not support general capability claims.
</toggle>

<toggle heading="h3">5. Why is a four-step task more informative than a calculator-only task?

A. It requires observable state to flow through multiple validated operations.

B. It guarantees generalization to any domain.

C. It removes the need for a safety gate.

**Answer: A.** The episode tests planning, dependency ordering, memory interaction, and an independent final oracle while retaining bounded scope.
</toggle>

## Stage 38 — bounded concurrent fork/join execution

Stage 37 could *describe* a fork/join graph and execute it in topological
order, but the runtime still treated every node as a sequential action. Stage
38 moves the graph into a bounded concurrent executor. This matters because a
branch is only a meaningful runtime primitive if independent branches can make
progress without waiting on one another.

> **Definition — branch isolation:** a worker receives a private, resolved
> argument tree and a snapshot of completed outputs. The coordinator publishes
> a branch result only after the whole ready frontier finishes. A sibling
> therefore cannot observe an undeclared intermediate value.

### Intuition

For this graph:

```text
source
├── uppercase ──┐
└── length ─────┘
```

`uppercase` and `length` become ready together. The coordinator submits both
to a bounded worker pool, waits for the frontier, and then exposes both
terminal results. The number of sinks is derived from the graph: no single
sink, sink name, or pipeline shape is hard-coded.

If a branch fails, its descendants are marked `dependency failed`; an
independent sibling is still allowed to finish, but the complete graph is not
accepted. This preserves useful diagnostics without turning partial success
into verified success.

### Code

`ConcurrentTaskExecutor` adds four invariants:

1. only `parallel_safe` registered tools enter the worker pool;
2. stateful or unmarked tools remain serialized;
3. `SafetyGate` decisions are protected by a lock and still fail closed;
4. results are merged by the coordinator in deterministic topological order.

The report now exposes:

```python
report.sink_results       # all terminal StepResult objects
report.parallel_batches   # frontiers that actually overlapped
report.executor           # "concurrent"
```

The default pure tool set is also wider: echo, uppercase, lowercase, text
length, and concatenation can be composed with the existing calculator,
assertion, and memory primitives. These helpers remain allowlisted operations;
the model cannot install arbitrary Python code.

The product-facing `AgentTaskRuntime` now uses this executor by default. A
caller can bound the worker count, and the sequential `TaskExecutor` remains
available for compatibility and comparison.

### Verification

The local regression suite checks:

- two independent branches overlap through a `threading.Barrier`;
- one source fans out to uppercase and length branches;
- both sinks are returned in the report;
- an independent branch can complete while a failed branch causes the join to
  abstain;
- stateful tools are not accidentally parallelized;
- previous linear dataflow, planner, service, and generated-module tests still
  pass.

This is stronger than merely recording dependency metadata: the barrier test
would time out under a sequential executor. It still does not provide OS
process isolation or arbitrary code execution. The boundary is runtime
isolation through private arguments, bounded workers, allowlisted tools, and
fail-closed verification.

### Alternatives

#### One process per branch

| Pros | Cons |
|---|---|
| Stronger memory and crash isolation | Tool closures and live state require an IPC/serialization protocol |
| A runaway branch can be killed independently | Higher latency and a larger authority boundary |

The current executor is a safer incremental step because all tools are already
registered Python callables. A process sandbox is the next option if
untrusted code execution is ever introduced.

#### Always serialize all nodes

| Pros | Cons |
|---|---|
| Simplest reasoning and shared-state behavior | Wastes independent branch capacity |
| No worker coordination needed | Cannot test or exploit real fork/join progress |

Stage 38 keeps serialization as the default for stateful tools while allowing
explicitly safe pure operations to overlap.

### Limits and next experiment

The concurrency evidence is local and deterministic; no live API call is
needed to prove the executor's scheduling invariant. A future bounded live
episode should ask the authorized model to propose a multi-sink graph using
the wider primitive set, then compare sequential and concurrent execution under
the same plan and quota. That would measure planning plus runtime speedup
without claiming arbitrary autonomy or AGI.

### Bounded live check

The same three-node, two-sink task was sent once to each explicitly authorized
Adaption model after tightening the planner's byte-for-byte goal instruction.
Both models produced an accepted graph in one API call:

| Model | Steps | Sinks | Parallel frontier | Oracle |
|---|---:|---:|---|---|
| `stack:deepseek-v4-flash-1` | 3 | 2 | 2 branches | passed |
| `stack:qwen3-5-397b-1` | 3 | 2 | 2 branches | passed |

The independent sink oracle checked the two outputs as the set
`{"FORK JOIN", "9"}` without depending on the model's step IDs or ordering.
The initial stricter live attempt exposed a planner-format mismatch and was
recorded as abstention; the bounded rerun with an explicit copy-verbatim
contract succeeded. This is useful interface evidence, not a claim that the
models invented arbitrary concurrency.
