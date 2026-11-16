# Stage 41 — Active hypothesis formation

## Background

Stage 40 could discover a new declarative program, but it still started with
examples selected by the researcher. Fitting those examples is not enough:
many programs can agree on a small sample and diverge elsewhere.

Stage 41 turns discovery into a bounded experiment loop:

1. enumerate a version space of typed programs;
2. keep every program consistent with the current observations;
3. find an input where surviving programs predict different outputs;
4. ask an independent environment for the observation;
5. remove the programs contradicted by that observation;
6. accept only when one program remains, or abstain when the budget is spent.

> **Boundary:** the teacher/environment is explicit and independent. This is
> active model selection, not a claim that the agent can manufacture truth
> without interaction with the world.

## Intuition

Two programs may both fit the demonstrations:

```text
observed: [1, 4, 9] -> [3, 5]
```

One may mean “take adjacent differences”; another may contain a coincidental
special case. The learner searches for an input where their predictions
differ, rather than collecting another arbitrary example. The selected input
is an experiment proposal. The environment labels it, and the observation
becomes evidence against the wrong hypothesis.

The proposal score prefers inputs with more distinct predicted outputs and a
more balanced partition of the current candidates. The learner therefore
spends its bounded test budget on information, not repetition.

## Code

`src/active_hypothesis.py` contains:

- `ActiveHypothesisLearner`, which maintains the version space;
- `ExperimentProposal`, which records the chosen input and prediction
  partition;
- `ActiveHypothesisResult`, which preserves the evidence trail and reports
  `solved`, `ambiguous`, `abstained`, or `budget_exhausted`;
- `teacher_from_expression`, used only for a sealed local experiment.

The learner does not trust agreement among its own candidates. A candidate
that fits the demonstrations but disagrees with the independent teacher is
counted as a rejected overfit candidate.

## Verification

Run:

```bash
PYTHONPATH=src python tests/test_active_hypothesis.py
PYTHONPATH=src python tests/test_open_world_synthesis.py
```

The local sealed experiment uses the hidden program
`map_sub(pairwise(input))`. Starting from two demonstrations, the learner
selected two disagreement tests, rejected six inconsistent candidates, and
left one candidate. Under the status boundary, that result is
`provisional_accept`, not `verified_accept`: no independent predictive
criterion exists yet. With zero experiment budget it reports
`budget_exhausted`, executes zero teacher calls, and does not call an
ambiguous fit “solved”.

This is stronger than a train/test split in one respect: the test inputs are
chosen after inspecting the current hypotheses. It is still bounded to the
DSL and to a teacher that supplies observations.

The live protocol made one bounded request per model. Qwen proposed a valid
DSL hypothesis that passed both held-out cases and supplied a novel experiment
input. DeepSeek's proposal was rejected by the local DSL/execution checks.
The local active learner reached `provisional_accept` in two tests and rejected
six overfit candidates. These are separate measurements: the live model
proposal is not treated as the teacher, and the local sealed teacher is not
evidence that the model solved an open-world task.

### Status and effect boundary

`verified_accept` is deliberately unreachable in this stage. A sole surviving
program is only `provisional_accept` until a later predictive-acceptance
criterion exists. `HypothesisArchive` stores provisional programs separately
from verified programs, and `HypothesisEffectExecutor` asks `SafetyGate` before
any effect. Every non-verified status is denied before the effect callback is
called.

## Alternatives

### Random test generation

| Pros | Cons |
|---|---|
| Simple and inexpensive | Can waste the budget on inputs where all hypotheses agree |
| Easy to parallelize | May miss rare counterexamples |

### Pick the shortest fitting program

| Pros | Cons |
|---|---|
| Very low latency | Simplicity is not evidence of correctness |
| Useful as a prior | Cannot detect a short but wrong hypothesis without experiments |

The implemented loop uses complexity only as enumeration order; it does not
promote the first fitting program without disagreement tests.

## Suggested people to talk to

A program-synthesis or active-learning researcher should review whether the
proposal score is a meaningful information criterion. A formal-methods
reviewer should audit the typed DSL and the distinction between evidence and
proof.

## Quiz

<details>
<summary>1. What makes a test proposal informative?</summary>

The surviving hypotheses must predict at least two different outputs for its
input. Repeating an input on which all candidates agree adds no discrimination.
</details>

<details>
<summary>2. Why is the teacher callback explicit?</summary>

The learner cannot use its own consensus as ground truth. The callback models
an independent environment or evaluator that supplies the observation.
</details>

<details>
<summary>3. What happens when the budget is zero?</summary>

The learner does not guess. If multiple programs remain, it reports ambiguity
or budget exhaustion and returns no trusted hypothesis.
</details>

<details>
<summary>4. Does rejecting six candidates prove the remaining program universally correct?</summary>

No. It proves only that those candidates disagreed with the observed
experiments. The conclusion is scoped to the tested DSL, inputs, and teacher.
</details>

<details>
<summary>5. What is the next open problem?</summary>

The system must decide which goals and environments to investigate, and it
needs useful evaluation when the environment does not expose an exact label.
</details>