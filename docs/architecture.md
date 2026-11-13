# Reference Architecture

![architecture](../assets/agi-architecture.png)

The harness treats the base model as a **policy** and surrounds it with the
components a general agent needs. Each block can be built, swapped, and measured
independently.

## Blocks

**Base Model (policy).** `stack:deepseek-v4-flash-1` via the Adaption API, called
through `src/adaption_client.py`. Optionally fine-tuned/adapted. A component, not
the whole system.

**Perception / I/O.** Normalizes inputs (text, files, tool outputs, env signals)
into context; renders outputs into actions or messages.

**Cognitive Core (agent loop).** What makes behavior general:
- Planner — goal -> ordered sub-tasks.
- Reasoner — multi-step, tool-augmented thinking.
- Critic — self-eval: verify, check constraints, reflect, decide to retry.
- Controller — routes each step to tools, memory, or another model call.

**Memory & World Model.** Episodic log + semantic facts (vector + graph store);
a world model that predicts action consequences for look-ahead.

**Tools / Actuators.** Sandboxed code execution, retrieval, other effects. Every
externally effective action is approval-gated.

**Learning Loop.** Adaptation / reinforcement fine-tuning via Adaption, a reusable
skill library, eval-driven updates accepted only when evaluations improve.

**Safety & Alignment Layer (cross-cutting).** Between the core and any real-world
effect: approval gates on sensitive/irreversible actions, policy/guardrails and
aligned refusal, sandboxed code execution, provenance + audit logging.

**Evaluation.** Generality benchmarks and transfer / OOD tests.

## Data flow (one agent step)

1. Perception builds context from goal, memory, latest observations.
2. Controller asks the Base Model for the next thought/action.
3. Planner/Reasoner/Critic refine it; the Critic may reject and loop.
4. Any external-effect step passes the Safety layer (approval, sandbox, logging).
5. Results update Memory/World Model; the Learning Loop may record a skill.
6. Repeat until the goal is met or escalated to a human.

## Design principles

- Model is replaceable (the policy is an interface).
- Gate effects, not thoughts.
- Everything measurable (each block has an evaluation hook).
- Fail safe: unknown states default to “ask a human.”
