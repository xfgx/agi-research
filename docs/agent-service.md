# Product-facing autonomous agent service

## Purpose

The repository now has a user-facing session runtime rather than only benchmark entry points. `src/agent_service.py` accepts an arbitrary user goal, lets the model choose among registered capabilities, feeds observations back into the same session, and persists useful state across invocations.

The model is a policy, not an authority. It can propose `ACTION` or `FINAL`, but the runtime owns parsing, tool allowlisting, argument validation, safety decisions, filesystem boundaries, output verification, and persistence.

## Capabilities

The initial product surface is deliberately useful and bounded:

- persistent facts with `remember` and `recall`;
- read-only workspace discovery with `list_workspace`;
- bounded UTF-8 text reads with `read_file`;
- session history containing action summaries, not raw model generations;
- fail-closed behavior for malformed actions, unknown tools, invalid arguments, and workspace escape attempts;
- atomic JSON state replacement to avoid half-written sessions.

Writing files and other externally effective actions are not silently enabled. They require a separately configured approval path before being added.

## Running it

```bash
export ADAPTION_API_KEY='...'
python scripts/run_agent.py \
  --session personal \
  --workspace /path/to/project \
  'inspect the project and remember the most important architectural constraint'
```

The key is read from the environment and is never printed. The default state file is `.agent-state.json`; keep it outside a repository when it may contain private facts.

## Verification

Offline tests cover persistence across two agent instances, workspace traversal rejection, empty-goal abstention, strict action parsing, and the step budget. The live smoke run uses a single bounded session against the explicitly authorized Adaption endpoint and records only the final status, action names, and answer.

This is a working general-purpose agent shell, not a claim of AGI. It can converse through a tool loop and retain state, but broad competence, reliable self-improvement, and robust transfer remain open research problems.

## Next product capabilities

The next additions should be selected by user value rather than by toy score:

1. pluggable connectors with per-tool permissions;
2. task queues and resumable long-horizon jobs;
3. durable provenance for facts and decisions;
4. user-approved write actions with reversible transactions;
5. model-independent evaluation of whether the agent actually completed the requested goal.
