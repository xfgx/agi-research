# Answer, ask, or abstain

## Background

Active evidence acquisition can identify a useful experiment, but a system
still needs a policy for deciding when to answer the user, when to ask a
question, and when to stop. Without that boundary, an experiment planner can
turn every ambiguous task into an unbounded interaction loop.

## Hypothesis

The next cognitive primitive is a three-way decision:

```text
answer  = current scoped hypotheses agree
ask     = a bounded safe probe can reduce disagreement
abstain = the task is unknown or no observable probe exists
```

This is stronger than unconditional refusal but safer than confidence-based
guessing. Crucially, the model does not get to invent the probe. The local
policy selects it from the current VersionSpace and rejects stale probes if
the evidence changed in the meantime.

## Intuition

After `5*5=25` and `9*9=81`, `17*23` is not answerable: several slot bindings
survive. The policy returns `ask_probe`, for example with a non-equal operand
pair. If the verified answer to that probe is multiplication, the same task
becomes answerable.

After `3*7=21`, the remaining `p0*p1` and `p1*p0` hypotheses are
observationally equivalent for multiplication. Asking another arithmetic
probe cannot distinguish them, so the policy returns `abstain` rather than
pretending that another question would help.

## Code

`src/question_policy.py` exposes `QuestionPolicy.decide()` and returns a
`Decision` with one of the three kinds. `apply_verified_probe()` requires the
probe to still be the locally selected probe; this prevents a delayed or
model-replayed question from being applied to a changed hypothesis space.

`run_with_local_probe()` is only a deterministic test helper. A production
adapter must put the probe behind an explicit, separately authorized
question/observation channel.

## Verification

The tests cover:

1. asking on aliased hypotheses;
2. turning a verified local probe into a correct answer;
3. abstaining on unknown operators;
4. abstaining on observational equivalence;
5. rejecting stale probes.

Run:

```text
PYTHONPATH=src python -m pytest tests/test_question_policy.py
```

## Limitations and next experiment

The policy currently uses arithmetic VersionSpace and a uniform prior. It does
not yet parse natural-language questions or price information gain against
latency and API cost. The next experiment is a sealed passive-versus-active
comparison at equal budget: measure answer accuracy, false admissions,
abstentions, question count, and cost on new task families.