# Stage 40 — Open-world program synthesis

## Background

The earlier stages learned to select and compose operations that the runtime
already knew by name. That is useful engineering, but it cannot demonstrate a
capability absent from the registry. A new capability must instead be
represented as a program that the system can derive from experience.

This stage introduces a deliberately small typed algebra over integer
sequences. Its nodes are generic language constructs: `pairwise`, `map_add`,
`map_sub`, `sort`, `reverse`, `unique`, `filter_sign`, and bounded `take`.
There is no `adjacent_difference` tool. If the examples require adjacent
differences, the learner must discover `map_sub(pairwise(input))`.

> **Boundary:** this is open-world synthesis relative to the old named-tool
> registry, not open-ended intelligence. The algebra, types, and interpreter
> are still designed by the researcher.

## Intuition

Suppose the system sees:

```text
[1, 4, 9]       -> [3, 5]
[2, 5, 10, 11]  -> [3, 5, 1]
```

No registered tool says “calculate adjacent differences”. The generic
interpreter can nevertheless express the idea:

```text
map_sub(pairwise(input))
```

`pairwise` changes a sequence into neighbouring pairs; `map_sub` applies the
generic subtraction operator to each pair. The name of the resulting skill is
the expression itself, not a hand-written operation ID.

## Code

`src/open_world_synthesis.py` contains four layers:

1. **Typed AST** — `Expr` is a closed, serializable data structure. It is not
   Python code and cannot invoke arbitrary functions.
2. **Interpreter** — `evaluate` performs type checking, bounded input/output
   checks, and deterministic execution.
3. **Synthesizer** — `ProgramSynthesizer` enumerates generic expressions by
   depth and finds the first program matching training examples. It has no
   task-specific mapping.
4. **Verifier** — `IndependentSynthVerifier` executes held-out examples and
   optional metamorphic properties. Properties can reject a candidate, but they
   cannot replace exact held-out evidence.

The live evaluation asks the Adaption model for only a DSL expression. The
local parser rejects all other syntax; the local interpreter and verifier
decide whether the candidate is accepted.

## Verification

Offline:

```bash
PYTHONPATH=src python tests/test_open_world_synthesis.py
```

The tests verify:

- synthesis of a capability not present as a named registry entry;
- execution on unseen inputs;
- independent held-out and property evidence;
- refusal when exact held-out evidence is absent;
- rejection of ill-typed programs.

The bounded live evaluation is:

```bash
export ADAPTION_API_KEY='...'
python evals/live_open_world_synthesis.py
```

It uses one request per model, does not persist raw responses, and prints only
aggregate status. A successful result must show `accepted: true`,
`exact_held_out: 2`, and `program_is_registry_free: true`.

## Alternatives

### Arbitrary generated Python

| Pros | Cons |
|---|---|
| Much larger search space | Unsafe execution and difficult reproducibility |
| Can express richer algorithms | Requires a real sandbox, resource controls, and dependency policy |

### Neural execution without a symbolic program

| Pros | Cons |
|---|---|
| Better coverage for natural-language tasks | Harder to audit and independently replay |
| Does not require a hand-built DSL | Weak evidence when no external oracle exists |

The current DSL is intentionally safer and more falsifiable than both
alternatives.

## Suggested people to talk to

The most useful review would come from someone familiar with program
synthesis, typed interpreters, and evaluation methodology. A second reviewer
with sandboxing or language-runtime expertise should audit the boundary before
the DSL is expanded.

## Quiz

<details>
<summary>1. Why is <code>map_sub(pairwise(input))</code> a new capability here?</summary>

Because it is a synthesized declarative program rather than a pre-registered
operation named `adjacent_difference`. It is still built from a deliberately
small generic algebra.
</details>

<details>
<summary>2. What prevents a model response from executing arbitrary code?</summary>

The response is parsed as a strict DSL expression and evaluated by a fixed
interpreter. Python evaluation and dynamic imports are not used.
</details>

<details>
<summary>3. Why are held-out examples still required?</summary>

A property or a self-consistent training fit can be misleading. Held-out
examples provide an independent exact check and remain the admission gate.
</details>

<details>
<summary>4. Does this stage prove AGI?</summary>

No. It demonstrates bounded program synthesis outside the former named-tool
registry. The DSL, type system, and interpreter remain researcher-designed.
</details>

<details>
<summary>5. What is the next scientific limitation to remove?</summary>

The system needs richer self-directed task formation and evaluation when no
exact oracle is available, while preserving a way to detect confident but
wrong programs.
</details>