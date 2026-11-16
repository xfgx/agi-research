# Proposal-only planning and guarded execution

## Background

The typed cognitive core defines task graphs, verification, episodic storage,
and exact outcome prediction. A graph alone does not create an agent loop: a
planner must propose one, an executor must run its steps, and the result must
be verified before it becomes an episode.

The important trust boundary is between proposal and effect. A model-backed
planner is allowed to be wrong; it is not allowed to bypass `SafetyGate`.

## Intuition

For a calculator task:

```text
goal
  -> planner proposes TaskGraph
  -> executor resolves calculator tool
  -> SafetyGate checks the call
  -> calculator returns observation
  -> PlanVerifier accepts the completed graph
  -> EpisodicStore records a verified episode
```

For a sensitive action without an approver:

```text
goal -> proposed send step -> SafetyGate denies -> episode is unverified
```

The executor never upgrades a denied or failed action into a successful
experience.

## Code

`StaticPlanner` is intentionally small and deterministic. It maps an exact
goal to a prebuilt graph. Later planners can use a language model, search, or
retrieval, but they must return the same typed boundary.

`TaskExecutor` walks the graph in topological order. It rejects unknown tools,
missing executable tools, denied effects, and tool exceptions. It sends all
results through `PlanVerifier`; if an `EpisodicStore` is configured, it records
both successful and failed episodes with their verification state.

This is not a sandbox for arbitrary code. The existing tool registry remains
the only execution surface, and sensitive tools remain fail-closed.

## Verification

The offline tests verify:

- a proposal can be executed through `calculator`;
- a verified episode is stored only after the plan succeeds;
- a sensitive action is denied without approval;
- an unknown tool cannot become a verified episode.

Run:

```text
PYTHONPATH=src python -m py_compile src/*.py
```

Then run the direct test harness described in
`docs/cognitive-core.md`.

## Alternatives

### Let the model execute its own plan

| Pros | Cons |
|---|---|
| Fewer controller components | Model output becomes an authority boundary |
| Quick prototype | Harder to audit, verify, or revoke effects |

### Queue all plans for human execution

| Pros | Cons |
|---|---|
| Strong effect isolation | No autonomous tool-use loop |
| Simple approval semantics | Poor throughput and no useful offline autonomy |

The current design preserves autonomy for non-sensitive tools while keeping
external effects behind the existing gate.

## Suggested reviewers

The repository maintainer should review the SafetyGate-to-executor boundary.
An evaluation-focused reviewer should verify that failed episodes cannot enter
the verified retrieval path.

## Quiz

<details>
<summary>1. Can the planner call a tool directly?</summary>

No. It only proposes a `TaskGraph`; the executor owns tool lookup and all
SafetyGate checks.
</details>

<details>
<summary>2. What happens when an unknown tool is named?</summary>

The step fails and the plan cannot be verified. It is not silently skipped or
treated as successful.
</details>

<details>
<summary>3. When is an episode marked verified?</summary>

Only after all graph steps succeed and the verifier accepts the result set.
</details>