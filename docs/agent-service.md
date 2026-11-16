# Product-facing autonomous agent service

## Purpose

The repository now has a user-facing session runtime rather than only benchmark entry points. `src/agent_service.py` accepts an arbitrary user goal, lets the model choose among registered capabilities, feeds observations back into the same session, and persists useful state across invocations.

The model is a policy, not an authority. It can propose `ACTION` or `FINAL`, but the runtime owns parsing, tool allowlisting, argument validation, safety decisions, filesystem boundaries, output verification, and persistence.

## Coloured modules, activation, and temperature

The proposed “coloured neurons” idea is implemented as an inspectable
conditional-computation layer, not as a claim that the closed provider exposes
individual transformer neurons:

- `memory` is blue;
- `workspace` is green;
- `reasoning` is yellow;
- `verification` is red.

The router scores module tags against the goal and injects only the selected
module instructions into the next model call. At temperature `0` it selects a
deterministic top-k set. At a positive temperature it samples from the same
registered set with a seeded random generator. Thus “turning neurons on and
off” becomes a measurable capability-routing hypothesis, while temperature
controls exploration of the routing policy rather than secretly changing model
weights.

The first live pilot was intentionally small and is not a causal claim. Across
two independent runs per setting on the same read-only project-inspection goal,
`temperature=0.0` completed `1/2` and `temperature=0.8` completed `2/2`.
The failed greedy run exhausted five steps after repeating
`list_workspace`/`read_file`; the other three runs completed with
`list_workspace → read_file → remember`. All four runs selected the same
`workspace` and `memory` modules. This is a useful failure signal, not proof
that temperature improves autonomy: ordinary provider sampling is confounded
with the routing prompt, and the selected module set did not change.
Repeated cost-matched trials and a provider-side temperature comparison are
required before making a causal claim.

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
6. repeated cost-matched module-routing trials on unseen tasks;
7. a real provider-side temperature comparison only if the API contract confirms
   that parameter is supported.
