# Research Agenda

Staged plan. Each stage lists what we build and — more importantly — how we
**measure** it. No timelines; advance only when exit criteria pass.

## Stage 0 — Harness & baselines
**Build:** Adaption client, a single agent loop (Controller + one tool), logging,
a benchmark runner.
**Measure:** base-model scores on a fixed held-out task set (reasoning, code,
tool-use) — the baselines every later change must beat.
**Exit:** reproducible runs; results logged with provenance.

## Stage 1 — Cognitive core
**Build:** Planner, Reasoner, Critic with explicit self-eval and retry.
**Measure:** long-horizon task success and error-recovery rate.
**Exit:** measurable lift over Stage 0 on multi-step tasks.

## Stage 2 — Memory & world model
**Build:** episodic + semantic store; a world model predicting action outcomes.
**Measure:** cross-session recall tasks; world-model prediction accuracy.
**Exit:** memory improves held-out success; predictions calibrated.

## Stage 3 — Learning loop
**Build:** adaptation / reinforcement fine-tuning via Adaption; a skill library.
**Measure:** improvement from experience without catastrophic forgetting.
**Exit:** net positive transfer; no regression on prior task families.
**Status:** Stage 3b implements an eval-gated program-skill loop (`src/learner.py`,
`evals/self_learning.py`). Offline mechanism checks pass; the exit criterion with a
real base model is **not yet verified** (needs a bounded live run).

## Stage 4 — Generality evaluation
**Build:** a broad, rotating suite of held-out task families.
**Measure:** transfer / OOD performance; the in-distribution vs OOD gap.
**Exit:** competent performance on task families introduced after build.
**Status:** Stage 4a (`src/curriculum.py`) lets the agent invent new families after build;
live run: OOD 59% -> 100% on 6 self-invented + 2 built-in families (see
`docs/results-stage4a-curriculum.md`). Limited to algorithmic, programmatically checkable
tasks, so the exit criterion for *broad* generality is **not** met.

## Cross-cutting: Safety & alignment (every stage)
- Approval gates on all externally-effective actions; sandbox generated code.
- Audit log of each action with its justification.
- Red-team each new capability before granting more autonomy/tools.
- “Unknown -> ask a human” as the default branch.

## Evaluation principles
- Held-out beats leaderboard.
- Track calibration, not just accuracy.
- Each capability claim maps to a falsifiable test.
- Reproducible: fixed seeds, logged configs, versioned benchmarks.

## Not claimed
Completing these stages is **not** asserted to yield AGI; it is a way to make
progress legible and to fail fast on approaches that don't generalize.
