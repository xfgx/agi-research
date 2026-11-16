# Stage 39 — process-isolated DAG execution

## Background

Stage 38 introduced real overlap for independent branches, but its workers
still executed registered Python callables inside the agent process. That
boundary was useful for dataflow isolation, yet a buggy or runaway operation
could still consume the coordinator's address space or block a thread.

Stage 39 adds a narrower, stronger boundary for pure declarative operations:
one fresh worker process per step, one versioned JSON request, one versioned
JSON response, and independent time and address-space limits. The parent
retains ownership of the graph, tool allowlist, safety decision, and
verification.

> **Definition — process-isolated step:** the worker receives an operation
> identifier and JSON arguments, not a Python callable or the graph. It can
> execute only an operation present in the worker's static registry.

## Intuition

For two independent branches, the parent does not send the whole graph to two
workers. It resolves each branch's declared references first, then sends
private requests:

```text
parent coordinator
├── {"version": 1, "operation": "uppercase_text", ...} → process A
└── {"version": 1, "operation": "text_length", ...}   → process B
```

Each process has its own address space and lifetime. A timeout terminates only
that worker. A memory limit applies to that worker. The coordinator publishes
neither result until the frontier completes, so an undeclared sibling edge
cannot become an accidental communication channel.

## Code

`src/process_executor.py` provides:

- `ProcessLimits` with bounded timeout and memory settings;
- `ProcessTool`, an allowlisted operation contract;
- `run_isolated`, the versioned request/response IPC call;
- `ProcessIsolatedTaskExecutor`, which schedules ready graph frontiers and
  returns multiple sink results;
- a static registry of pure text operations, including case transforms,
  trimming, reversing, word counting, space replacement, prefix/suffix,
  concatenation, and SHA-256 formatting.

The worker never imports a model response as code and never receives a
callable from the parent. It looks up the operation by name in its own
registry. Request and response sizes are bounded, and malformed protocol
objects fail closed.

The memory limit uses `resource.RLIMIT_AS` where the platform provides it.
The returned `memory_limit_enforced` flag prevents callers from mistaking a
platform without that primitive for a fully memory-bounded run.

## Verification

Local checks cover:

1. successful uppercase execution over versioned JSON IPC;
2. termination of a bounded sleep worker after an independent timeout;
3. rejection of a large allocation under the worker's address-space limit;
4. equality of sequential and concurrent sink outputs over eleven terminal
   branches and fifteen registered process primitives;
5. actual concurrent frontier reporting.

The benchmark uses `max_workers=1` and `max_workers=4` with identical graphs
and limits. In the validated run, sequential execution took approximately
`0.8723s` and process-concurrent execution `0.5066s`, a `1.72×` speedup. This is
a local scheduling measurement, not a model capability score.

The comparison intentionally checks the set of sink outputs, not their order.
That keeps the oracle independent of the graph's branch naming and ordering.

### Bounded live check

The authorized Adaption models were each given a six-step plan: one
`echo_text` source followed by five independent sinks from the broader
process registry (uppercase, lowercase, reverse, word count, and SHA-256).
The local oracle checked the five-output set without using model-selected
step IDs.

| Model | Steps | Sinks | Process frontier | Oracle |
|---|---:|---:|---|---|
| `stack:deepseek-v4-flash-1` | 6 | 5 | 5 workers | passed |
| `stack:qwen3-5-397b-1` | 6 | 5 | 5 workers | passed |

Each run used one bounded API call and then executed all six operations in
fresh local worker processes with a 2-second per-step timeout and a 128 MiB
address-space budget. Reported API costs were approximately `$0.000853201`
and `$0.00407448`. The live result demonstrates integration of model planning
with the process executor; it does not demonstrate arbitrary primitive
invention or AGI.

## Alternatives

### Thread workers with branch-local snapshots

| Pros | Cons |
|---|---|
| Lower startup overhead and simpler access to existing tools | No address-space isolation; a hung callable can hold the process |
| Works with stateful Python integrations | Requires explicit thread-safety contracts |

Stage 38 retains this path for existing stateful tools. Stage 39 is the
stronger option for pure operations that can cross a JSON boundary.

### Long-lived worker pool

| Pros | Cons |
|---|---|
| Lower process startup cost for many small steps | More complicated worker reset, state leakage, and kill semantics |
| Better throughput for trusted pure operations | A poisoned worker can affect later tasks |

Fresh-per-step workers are slower, but they make lifetime and memory ownership
easy to reason about. A pool can be evaluated later with explicit reset
protocols and per-request quotas.

## Suggested people to talk to

- A runtime engineer should review the IPC framing, timeout cleanup, and
  behavior when a worker exits without a response.
- A systems engineer should review the portability and semantics of
  `RLIMIT_AS`, especially on platforms where it is unavailable.
- An evaluation engineer should review whether the sequential/concurrent
  comparison uses identical graphs, limits, and oracle semantics.

## Quiz

<toggle heading="h3">1. What crosses the process boundary?

A. The complete Python graph and model object.

B. A versioned JSON request containing an operation name and arguments.

C. An executable code string.

**Answer: B.** The worker receives data, performs a static registry lookup, and
returns a versioned JSON response.
</toggle>

<toggle heading="h3">2. What happens when a worker exceeds its timeout?

A. The whole agent process is restarted.

B. The worker is terminated and the step fails.

C. The model is allowed to bypass the step.

**Answer: B.** The coordinator kills only the bounded worker and the graph
remains unverified if a required step failed.
</toggle>

<toggle heading="h3">3. Why is `memory_limit_enforced` returned?

A. To report the model's confidence.

B. To distinguish a real address-space limit from a platform where that OS
primitive is unavailable.

C. To let the worker choose its own memory budget.

**Answer: B.** The parent owns the limit and must not overclaim enforcement.
</toggle>

<toggle heading="h3">4. Why compare sink output sets instead of ordered lists?

A. The oracle should not depend on branch naming or model-emitted order.

B. Order never matters in any task.

C. The executor discards all provenance.

**Answer: A.** This experiment treats the terminal results as a multi-sink set;
other tasks may explicitly require ordering.
</toggle>

<toggle heading="h3">5. What does the benchmark establish?

A. A local throughput difference for the same graph and limits.

B. That the model invented arbitrary new algorithms.

C. That AGI has been solved.

**Answer: A.** The benchmark validates an execution mechanism and its oracle,
not general intelligence.
</toggle>