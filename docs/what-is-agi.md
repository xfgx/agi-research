# What is AGI?

> Working document. Where it makes empirical claims, add citations from the
> literature and the [Adaption docs](https://docs.adaptionlabs.ai/).

## A working definition

**Artificial General Intelligence (AGI)** is a system that can learn, reason,
and act competently across a *broad, open-ended* range of tasks at or above
human level, including tasks it was not specifically built or trained for —
transferring knowledge to genuinely new situations rather than pattern-matching
to its training distribution.

Two words carry the weight:

- **General** — not narrow. A chess engine is superhuman but narrow. AGI must
  handle novelty across domains without being re-engineered for each one.
- **Autonomous competence** — it can set sub-goals, seek information, use tools,
  recover from error, and improve, rather than only responding to one prompt.

## Capabilities a candidate AGI should demonstrate

1. **Transfer & generalization** — strong performance on held-out task families.
2. **Multi-step reasoning & planning** — decompose goals, keep state, backtrack.
3. **Grounded world model** — maintain/update beliefs; predict consequences.
4. **Memory** — episodic (what happened) and semantic (what is true).
5. **Tool use & acting** — call tools/APIs, run code, integrate results.
6. **Self-evaluation** — detect errors, verify claims, know when uncertain.
7. **Continual learning** — acquire skills without catastrophic forgetting.
8. **Alignment under autonomy** — respect constraints; defer to humans.

## AGI vs. a strong LLM

| Dimension | Strong LLM (today) | AGI target |
|---|---|---|
| Scope | Broad but shallow transfer | Robust transfer to new task families |
| Horizon | Short (one turn) | Long, stateful, self-correcting |
| Learning | Fixed weights at inference | Continual, experience-driven |
| World model | Implicit, inconsistent | Explicit, updatable, predictive |
| Reliability | Confident errors | Calibrated uncertainty + verification |
| Autonomy | Prompt-driven | Goal-driven with oversight |

## Open problems

- Robust generalization vs. memorization (needs OOD / held-out evaluation).
- Long-horizon reliability (error compounds; verification matters).
- Grounding symbols to a checkable world model.
- Continual learning without forgetting.
- Alignment & control: more capable + autonomous => actions must be gated,
  auditable, and reversible.

## Why “measure first”

Every capability claim above must map to a falsifiable evaluation in
[`research-agenda.md`](research-agenda.md). Demos are hypotheses; benchmarks on
held-out task families are evidence.
