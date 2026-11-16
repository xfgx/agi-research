# Phase 0: a world that does not answer questions

## Background

The earlier stages used an explicit teacher: the learner selected an input and
received the correct output. That is useful for testing synthesis, but it is
not an environment. A teacher is already an oracle.

Phase 0 therefore introduces a smaller boundary:

```text
World.step(action) -> Observation
```

The agent sees the consequence of an action and nothing else. The hidden
relational state is owned by the world. There is no reward, score, reset-to-task
operation, or `query` method.

`RelationalWorld` contains objects, containers, hidden occupancy, open/closed
relations, stochastic drift, a latent mode, and a latent causal key. The key
changes the signals produced by inspection and can be sampled one bit at a
time, but it is never returned as a field.

> **Boundary:** the evaluator may use private audit hooks to measure whether
> the world was recoverable. Those hooks are not present in the `World`
> protocol and are never passed to an agent.

## Intuition

The right first question is not whether an agent can solve a task. It is
whether the environment contains hidden structure that cannot be reconstructed
from a short random trajectory.

A random agent receives a public history such as:

```json
{"action": {"name": "inspect", "argument": "atrium"},
 "observation": {"time": 1, "action": "inspect",
                 "payload": {"event": "inspection_signal",
                             "signal": 3}}}
```

That record does not contain object locations, the latent key, or the complete
causal state. The separate `MajorityStateDecoder` is trained only on public
histories and evaluator-only labels. It cannot call the world or inspect its
state.

## Code

- `src/world.py`
  - `World`, `Action`, and `Observation` define the environment boundary.
  - `RelationalWorld.step()` advances a persistent clock and returns raw
    consequences.
  - `RandomAgent` and `run_random_episode()` form the weak audit baseline.
  - `MajorityStateDecoder` is a separate decoder baseline.
- `evals/phase0_world.py`
  - trains the decoder on bounded random traces and evaluates held-out traces.
- `tests/test_world.py`
  - checks hidden-state non-disclosure, monotonic time, replayability, and the
    transition criterion.

## Verification

Run:

```bash
PYTHONPATH=src:evals python tests/test_world.py
PYTHONPATH=src:evals python evals/phase0_world.py
```

The transition criterion is:

```text
full_state_exact_accuracy < 0.10
```

The default audit uses 64 training episodes, 128 held-out episodes, and 32
random actions per episode. This is a bounded empirical criterion, not a proof
that state reconstruction is impossible in every computational model or with
unlimited time.

## Ablations and limitations

The first ablation is intentionally simple: compare the hidden-state decoder
with and without public histories. A decoder that receives evaluator-only
state labels is not a valid agent and must not be used as evidence.

This phase does **not** demonstrate intelligence, planning, prediction, or
AGI. It only establishes a non-trivial environment boundary. The next phase
must add a forward model and compare it against persistence and shuffled-history
baselines on held-out transitions.