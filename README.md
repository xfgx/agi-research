# Autonomous Agent Runtime

A product-facing general-purpose agent runtime using a strong base model via the
[Adaption Responses API](https://docs.adaptionlabs.ai/). The runtime gives a
model a persistent session, a bounded set of capabilities, observations, and
safe continuation across turns.

> **Honest framing.** This is a working autonomous-agent system, not a claim
> that AGI has been solved. No verified recipe for AGI is known. The project is
> focused on making useful autonomy real: persistent state, new-task handling,
> tool use, recovery, provenance, and safe external effects.

## Product surface

- `src/agent_service.py` — persistent user-facing autonomous session.
- `src/adaptive_modules.py` — inspectable conditional activation of coloured
  capability modules with deterministic or temperature-controlled routing.
- `src/self_generated_modules.py` — compile verified experience into pending
  declarative skills, compose runtime-owned typed operations without a
  per-operation compiler map, independently verify them, and persist only
  admitted modules.
- Stage 36 adds anonymous declarative composition steps and independent
  verification across multiple input/output representations.
- Stage 37 adds typed fork/join dependencies, cycle rejection, and
  topological execution of generated compositions.
- Stage 38 adds a bounded concurrent fork/join executor with branch-local
  argument snapshots, multiple sink results, and a wider set of pure text
  primitives. Stateful tools remain serialized unless explicitly marked
  parallel-safe.
- Stage 39 adds fresh process-per-step workers with versioned JSON IPC,
  independent timeout/address-space limits, and a sequential-versus-concurrent
  benchmark over a broader pure primitive registry.
- The current Qwen-only extension samples seed-generated task DAGs with new
  prerequisite structures and executes them through the unchanged action runtime.
  A bounded live run completed 4/4 graphs across three generated families with
  zero invalid actions or budget exhaustion. See `docs/generated-task-graphs.md`.
- The semantic graph extension samples heterogeneous task kinds (`observe`,
  `transform`, `send`, `confirm`, and others) with declared action/argument
  contracts. Qwen completed 5/5 live graphs covering all four generated graph
  families; see `docs/generated-semantic-graphs.md`.
- The hold-out protocol extension uses new `measure`, `reconcile`, `redact`,
  `commit`, `validate`, `release`, and `audit` actions. Qwen completed 5/5
  graphs across all four families without changing the runtime; see
  `docs/heldout-action-protocols.md`.
- The latent-affordance extension hides the task-to-action mapping and makes
  Qwen infer it from rejection/acceptance consequences. Qwen completed 4/4
  graphs with 62 bounded trials and 32 wrong-affordance observations; see
  `docs/latent-affordance-inference.md`.
- The operation-discovery runtime admits only Qwen-proposed declarative
  programs that pass held-out and separate execution checks. In the live run,
  3/5 proposals were admitted and 2/5 were quarantined; see
  `docs/operation-discovery-runtime.md`.
- The self-testing extension asks Qwen to propose falsification inputs with
  each operation hypothesis. Independent separation, held-out, and execution
  gates admitted 4/5 proposals; one malformed proposal was quarantined. See
  `docs/self-testing-hypotheses.md`.
- The open-ended typed capability runtime lets Qwen invent capability names
  and compose a bounded typed kernel without adding a registry entry. After
  adding parameterized kernels and one bounded diagnostic repair attempt,
  live Qwen admitted 7/8 proposals in 12 calls after held-out and execution
  checks; effect grants remain fail-closed. See
  `docs/open-ended-typed-capabilities.md`.
- `docs/agi-evidence-roadmap.md` is the standing claim-gate plan. The first
  three-domain body-JSON run admitted 9/9 Qwen proposals across integer
  sequences, integer-pair sequences, and text in 11 calls. A separate
  no-repair run also scored 9/9 in 9 calls; local heuristic and seeded-random
  baselines scored 0/9 and 1/9. The ablation report records this as initial
  evidence, not a causal repair claim.
- `docs/qwen-math-challenge.md` records a bounded exact-combinatorics challenge
  with two independent local DP verifiers. The current Qwen run returned a
  structured but incorrect answer at length 16 and timed out at length 24.
- `docs/qwen-millennium-attempt.md` records a bounded Qwen attempt at the
  Riemann Hypothesis. Qwen honestly returned `cannot_solve`; no proof claim
  was accepted without formal verification.
- `docs/qwen-persistent-theorem-search.md` records a three-role persistent
  theorem-search loop. Its first live call hit gateway 504 before a checkpoint,
  so no search progress is claimed.
- `docs/qwen-iterative-math-search.md` records a bounded Qwen correction loop
  for the exact-combinatorics task; the local verifier remains authoritative.
- `docs/qwen-graph-certificate.md` records a Qwen-only graph-coloring
  certificate experiment with an independent edge checker.
- `docs/qwen-topological-certificate.md` records transfer to a different DAG
  certificate semantics with exact topological-order verification.
- `docs/qwen-independent-set-certificate.md` records a stricter exact
  optimization certificate with a locally computed maximum.
- `docs/qwen-general-optimization.md` records a cross-domain optimization
  evaluation across multiple finite optimization semantics, including
  held-out coverage and partition objectives.
- The same document records a bounded meta-objective experiment in which Qwen
  selects one task from a portfolio and is checked against a joint exact
  utility verifier.
- It also records a negative information-gain selection result against an
  exact entropy-reduction verifier, including a held-out transfer check.
- Stage 40 adds bounded open-world program synthesis: new capabilities are
  represented as typed declarative programs discovered from examples rather
  than as new named registry entries. See `docs/open-world-synthesis.md`.
- Stage 41 adds active hypothesis formation: maintain a version space, choose
  disagreement-maximizing experiments, query an independent environment, and
  abstain when evidence is insufficient. See `docs/active-hypothesis.md`.
- Stage 41 also adds a freeze/reveal predictive-acceptance contract with
  disjoint future inputs, commitment hashes, and a one-way promotion from
  `provisional_accept` to `verified_accept`. See
  `docs/predictive-acceptance.md`.
- Phase 0 starts a separate environment-first line: `src/world.py` provides a
  persistent relational world whose agent-facing contract exposes consequences
  but no reward, query, reset, or hidden state. See `docs/phase0-world.md`.
- Phase 1 adds a public-history forward model with 24-step held-out forecasts,
  persistence baseline, and shuffled-history ablation. It is accepted only
  when its relative log-loss beats both baselines. See
  `docs/phase1-forward-model.md`.
- Phase 1 also adds a one-way relative freeze/reveal contract: a candidate is
  promoted only if it beats an alternative on committed future batches
  without calibration degradation. See
  `docs/phase1-relative-acceptance.md`.
- Phase 1 cross-world evaluation now includes hidden numeric-dynamics and
  undocumented protocol worlds, plus an action-only ablation, in addition to
  the relational world. A result is
  accepted only when history-conditioned log-loss beats action-only,
  shuffled-history, and persistence baselines.
- The stronger action-only gate currently fails in both worlds; this negative
  result is recorded and blocks promotion to synthesis or self-generated goals.
- Relative freeze/reveal promotion now uses action-only as the required
  alternative; beating persistence alone cannot produce a verified model.
- A separate structured-probe ablation distinguishes uninformative random data
  from probing data; it does not alter the strict random-data gate or count as
  autonomous exploration.
- `scripts/run_agent.py` — CLI entry point using Adaption as the policy model.
- `src/agent.py` — lower-level model/tool loop and compatibility layer.
- `src/agent_runtime.py` — world/policy runtime with deterministic transition checks.
- `src/` — memory, learning, tool, safety, and planning components.
- `docs/agent-service.md` — how to run the product-facing agent.
- `docs/self-generated-modules.md` — experience-to-skill lifecycle and limits.
- `docs/autonomous-goal-ablation.md` — bounded Qwen self-goal versus random-goal
  evidence, structured contracts, recovery results, and limitations.
- `docs/long-horizon-recovery.md` — ordered mission recovery under a bounded
  evaluator-only disturbance.
- `docs/generated-mission-recovery.md` — recovery across seed-generated target,
  message, and route recombinations, including paired fresh-copy controls.
- `docs/latent-affordance-recovery.md` — paired recovery on opaque action
  affordance graphs.
- `docs/continual-memory-ablation.md` — ordered versus shuffled episodic-memory
  transfer on generated missions.
- `docs/qwen-world-model-heldout.md` — Qwen-only held-out public-history
  prediction against a smoothed baseline.
- `docs/qwen-recursive-world-model.md` — Qwen-only open-loop recursive
  prediction with calibration metrics.
- `docs/representation-discovery.md` — causal representation discovery from
  distinguishing interventions and Qwen transfer verification.
- `docs/process-isolation.md` — process workers, IPC, limits, and benchmark.
- `tests/` — offline checks that do not require a network or API key.

## Run a real session

```bash
export ADAPTION_API_KEY='...'
python scripts/run_agent.py \
  --session personal \
  --workspace /path/to/project \
  'inspect the project and remember the most important architectural constraint'
```

The CLI supports persistent facts, read-only workspace inspection, and bounded
multi-turn tool use. State is written atomically to `.agent-state.json` by
default; store it outside a repository when it may contain private facts.

The model can propose only `ACTION: <tool> <json>` or `FINAL: <answer>`. Every
action is allowlisted and validated locally. Unknown actions, malformed input,
workspace traversal, and unavailable facts fail closed. Write operations are not
enabled by default and require a separate approval path.

## Development

```bash
python -m py_compile src/agent_service.py scripts/run_agent.py
PYTHONPATH=src python tests/test_agent_service.py
PYTHONPATH=src python tests/test_dataflow_runtime.py
```

The repository also contains research components for memory, evidence
acquisition, continual learning, and compositional transfer. They are
components of the runtime, not evidence that AGI has already been built.

The coloured-module layer is an agent-level approximation of conditional
computation. The current Adaption endpoint does not expose individual hidden
neurons or prove that module routing changes internal representations.
