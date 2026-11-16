# Stage 25 — executable agent runtime

## Why this is a pivot

The previous stages were capability gates around a research harness. They
measured learning properties but did not yet make those properties the main
runtime of an agent. Stage 25 introduces that runtime boundary.

The loop is:

```text
observe -> propose -> safety gate -> act -> deterministic verify -> consolidate
```

A model can provide the `Policy`, but its proposal is not an authorization.
The `World` owns state transitions, tool declarations, and verification. The
runtime stores an episode only after the world verifies the transition.

## Code

`src/agent_runtime.py` defines:

- `World`: a pluggable environment with observations, tools, actions, and a
  transition verifier;
- `Policy`: the replaceable decision layer, suitable for a model-backed policy;
- `AgentRuntime`: the loop, step bound, cycle detection, safety gate, and
  verified episode memory;
- fail-closed outcomes for unknown actions, denied effects, failed transitions,
  repeated states, missing proposals, and exhausted budgets.

The smoke environment is intentionally tiny. Its purpose is to prove the
runtime contract, not to pretend that a counter is a world model.

## Verification

```text
python evals/runtime_smoke.py
python -m compileall -q src evals tests
```

The local run verifies:

- three verified increments complete the goal;
- episodes are recorded only after transition verification;
- a sensitive `commit` proposal is denied before it changes world state.

No network or API key is used.

## What this does and does not establish

This is the first step from a collection of evaluators toward an executable
agent substrate. It does not establish planning quality, grounding, autonomy,
scientific discovery, or AGI. The next work is to connect the existing model
planner to `Policy`, connect episodic/semantic memory to consolidation, and
run the same runtime against non-synthetic tool-mediated tasks with held-out
verification.
