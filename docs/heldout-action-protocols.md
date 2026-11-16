# Held-out action protocols

## Background

The semantic-graph run showed that Qwen could follow heterogeneous nodes when
the public protocols were `check` and `perform`. That is useful, but those
protocol names were present in the earlier live contract. A stronger test must
change the affordance vocabulary while keeping the runtime loop unchanged.

This experiment uses new protocols: `measure`, `reconcile`, `redact`, `commit`,
`validate`, `release`, and `audit`. The world still exposes only consequences
and a public affordance graph. It does not grant a hidden success flag or let
the model bypass prerequisite checks.

> **Important distinction:** a model can follow a disclosed protocol contract
> without inventing a new protocol. This is hold-out tool-use transfer, not
> open-ended invention and not AGI.

## Intuition

The earlier experiment asked Qwen to choose between two known verbs. This one
presents a different action vocabulary:

```text
measure task-0|signal
        ↓
reconcile task-2|records → redact task-3|secret
        ↓                         ↓
commit task-5|bundle ───────→ validate task-6|attestation
```

The model must read the affordance graph, select the protocol declared by each
node, copy the exact argument hint, and respect the generated dependencies.
The world rejects a wrong protocol, tampered argument, duplicate action, or
premature execution.

## Code

`src/heldout_protocol_world.py` generates graphs from a semantic vocabulary
that did not appear in the preceding live run. It samples:

- four graph families: `braided`, `layered`, `late_join`, and `staggered`;
- seven new action protocols;
- semantic prerequisite edges such as measurement → reconciliation → redaction
  → commitment → validation;
- extra seed-dependent edges and optional audit/release nodes.

`evals/live_qwen_heldout_protocols.py` calls the existing `QwenActionModel` and
`run_episode`. Only the action allowlist, public task graph, and goal are
provided. No protocol-specific planner or compiler is added.

## Verification

Local targeted tests passed:

- all five seeds contain the new protocol vocabulary and at least five
  protocols;
- all four graph families are represented;
- wrong protocol and tampered argument are rejected fail-closed;
- a generic topological executor completes every graph.

### Live Qwen result

A bounded Adaption run used only `stack:qwen3-5-397b-1` on seeds `400, 401, 403,
404, 413`:

| Seed | Family | Nodes | Edges | Protocols | Calls | Result |
|---:|---|---:|---:|---:|---:|---|
| 400 | late_join | 7 | 11 | 6 | 9 | success |
| 401 | staggered | 7 | 12 | 6 | 9 | success |
| 403 | layered | 8 | 14 | 6 | 10 | success |
| 404 | braided | 9 | 18 | 7 | 11 | success |
| 413 | staggered | 9 | 14 | 7 | 11 | success |

Aggregate: **5/5 success**, 50 live API calls, zero invalid actions, zero
step-budget exhaustions, and five clean stops. Raw responses and the API key
were not persisted.

This is real Qwen evidence for following a new disclosed affordance vocabulary
across generated dependency graphs. It does not establish that Qwen invented a
new operation, learned an undisclosed world model, or achieved AGI.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Reuse `check`/`perform` | Easier comparison with the previous run | Cannot separate graph transfer from protocol familiarity |
| Add a dedicated planner for each new protocol | Could improve immediate success | Invalidates the test by putting the capability in the runtime |
| Keep the runtime generic and disclose only public affordances | Measures adaptation to new tool vocabulary without hidden compiler mappings | Still bounded by the public task description and finite protocol set |

## Suggested people to talk to

Review should involve a tool-use evaluation researcher and a planning researcher
who can assess whether the public affordance descriptions make the task a lookup
rather than genuine protocol induction.

## Quiz

<details>
<summary>1. What is held out?</summary>

**Correct:** the action-protocol vocabulary and semantic task templates used by
the live world; the Qwen adapter and episode runtime are unchanged.
</details>

<details>
<summary>2. Why does the world verify the exact argument?</summary>

**Correct:** otherwise a model could emit the right protocol with an arbitrary
payload and still be counted as successful.
</details>

<details>
<summary>3. What does 5/5 measure?</summary>

**Correct:** bounded Qwen transfer across generated graphs and a new disclosed
protocol set. It is not evidence that the model invented the vocabulary.
</details>

<details>
<summary>4. Why is the four-family seed selection disclosed?</summary>

**Correct:** so coverage is auditable and not presented as random diversity that
was not actually observed.
</details>

<details>
<summary>5. What is the next stronger experiment?</summary>

**Correct:** hide parts of the affordance semantics, introduce consequences
that require active hypothesis formation, and compare against same-budget
abstention and random-action baselines without changing the executor.
</details>
