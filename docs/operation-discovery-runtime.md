# Operation discovery at the runtime boundary

## Background

A runtime that only selects from named tools cannot demonstrate acquisition of a
new capability. The earlier latent-affordance experiment hid the mapping from
tasks to existing actions, which tested active tool discovery. The next step is
that the model proposes a declarative operation not present as a named tool.

This change reuses the safe typed algebra from `open_world_synthesis.py`, but
moves admission into an explicit runtime boundary. The model proposes only a
serialized expression. The local parser, bounded interpreter, independent
held-out verifier, and execution audit decide whether it may be admitted. A
proposal that is plausible on training data but wrong on held-out or execution
data remains untrusted.

> **Honest boundary:** the operation language is finite and researcher-defined.
> This demonstrates bounded program acquisition outside a named registry, not
> arbitrary invention or AGI.

## Intuition

For examples such as:

```text
[1, 4, 9]       -> [3, 5]
[2, 5, 10, 11]  -> [3, 5, 1]
```

Qwen may propose:

```text
map_sub(pairwise(input))
```

The runtime does not trust the name or the model. It parses the expression,
checks its types, runs an independent held-out case, and then executes it on a
separate audit input. Only if all gates pass is the operation stored as
admitted and allowed to run again.

## Code

`src/operation_discovery_runtime.py` provides:

- `DiscoveryTask`, separating training, held-out, and execution inputs;
- `OperationDiscoveryRuntime.admit_and_apply`, the proposal-only admission
  boundary;
- fail-closed parsing and held-out verification;
- an in-memory admitted-operation store that rejects execution of unadmitted
  programs.

`evals/live_qwen_operation_discovery.py` sends five bounded Qwen proposals for
five generated-style transformation tasks. It stores no raw response and uses
no task-specific compiler mapping. The operation name is the expression itself,
not a new registry entry.

## Verification

Local tests passed for:

- rejecting a training-fitting but held-out-wrong proposal;
- refusing execution before admission;
- admitting and replaying a held-out-verified declarative program.

### Live Qwen result

A bounded Adaption run used only `stack:qwen3-5-397b-1`, one call per task:

| Task | Qwen proposal | Held-out | Execution audit | Decision |
|---|---|---:|---:|---|
| adjacent difference | `map_sub(pairwise(input))` | pass | pass | admitted |
| adjacent sum | `map_add(pairwise(input))` | pass | pass | admitted |
| sorted unique | `unique(input)` | pass | fail | quarantined |
| positive sorted | `filter_sign(input)` | fail | — | quarantined |
| reverse unique | `reverse(unique(input))` | pass | pass | admitted |

Aggregate: **3/5 proposals admitted**, 2/5 rejected by the local runtime, 5 API
calls, zero unavailable calls, and all accepted programs were registry-free.
The two rejections are positive evidence for the effect boundary: matching one
held-out example was not enough when the separate execution audit failed, and a
held-out mismatch was not promoted.

This is a real Qwen result for bounded operation acquisition. It is not an AGI
claim: the DSL, examples, verifier, and audit contract remain designed in
advance.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Trust the model's operation text | Simple and flexible | Unsafe and unable to distinguish plausible from correct programs |
| Search the DSL locally without the model | Deterministic and reproducible | Does not test model-driven hypothesis formation |
| Model proposal plus independent runtime admission | Preserves model creativity while keeping effects fail-closed | Limited by the DSL and evaluator contract; two calls may be needed for richer tasks |

## Suggested people to talk to

Review should involve a program-synthesis researcher and a language-runtime or
sandboxing engineer. The first can assess whether the examples identify the
operation; the second can audit that malformed proposals cannot reach effects.

## Quiz

<details>
<summary>1. Why was `sorted unique` rejected even though its held-out case passed?</summary>

Because the separate execution audit input distinguished `unique(input)` from
the intended `unique(sort(input))`. Held-out agreement alone was not the final
effect gate.
</details>

<details>
<summary>2. What makes an admitted operation registry-free?</summary>

It is represented by a newly proposed declarative expression rather than a
pre-registered operation identifier such as `adjacent_difference`.
</details>

<details>
<summary>3. Why is the model not allowed to mark its proposal verified?</summary>

The local runtime owns parsing, independent verification, and admission. Model
fields cannot authorize effects.
</details>

<details>
<summary>4. What did the 3/5 result demonstrate?</summary>

Qwen can propose several useful declarative compositions, while the runtime
quarantines two incorrect proposals. It does not establish broad generality.
</details>

<details>
<summary>5. What is still missing for a stronger claim?</summary>

A larger independently generated task distribution, richer representations,
unknown affordances, and evaluation without a researcher-designed exact DSL
oracle.
</details>
