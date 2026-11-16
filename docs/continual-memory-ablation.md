# Continual-memory ablation

## Background

The fresh-copy controls show the cost of disturbance, but they do not test
whether experience from one episode helps a later episode. This experiment
separates explicit episodic memory from hidden model state.

One training mission is run first. The evaluator extracts only public action
names and public event names from its trace. New Qwen model instances then
solve three generated missions under three conditions: no memory, ordered
memory, and the same memory items shuffled.

## Intuition

If ordered experience is useful, it should improve transfer to new target,
message, and route combinations. If the gain survives shuffling, it may be
the memory content rather than its temporal structure. If neither differs
from fresh-copy, the current memory representation is not useful evidence of
continual learning.

> **Boundary:** the memory is an explicit prompt summary, not weight updates.
> This tests episodic-memory transfer, not autonomous self-improvement.

## Code

`evals/live_qwen_continual_memory_ablation.py`:

1. runs one training mission on seed 291;
2. stores only public action/event names;
3. creates a fresh Qwen model instance for every test episode;
4. tests seeds 303, 315, and 327 under all three conditions;
5. emits aggregate-safe metadata without raw responses or API keys.

The shuffled condition preserves the same items and changes only their order.
Arguments and hidden specifications are not copied from the training world.

## Verification

Local checks:

```text
python -m py_compile evals/live_qwen_continual_memory_ablation.py
all tests/test_*.py
```

Manual QA:

1. Confirm the training memory contains no private audit state.
2. Confirm every test condition uses a fresh Qwen instance.
3. Confirm all conditions use identical generated test seeds and budgets.
4. Compare ordered-memory, shuffled-memory, and fresh-copy success paired by
   test seed.
5. Repeat with at least five training seeds and held-out test families.

### Bounded live result

The Qwen run used one training episode and three held-out test seeds for each
condition. Fresh copy, ordered memory, and shuffled memory all succeeded on
3/3 episodes. The conditions used 34, 35, and 35 test API calls respectively.
No transfer gain or order effect was observed.

This is a negative result for the current public-trace memory design. It does
not demonstrate persistent world-model learning or continual improvement.
The aggregate artifact is
`artifacts/live_qwen_continual_memory_ablation.json`; raw responses and the
API key are not stored.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Public trace prompt (this change) | Auditable and easy to ablate; no hidden state | Limited memory capacity; not parameter learning |
| Persistent learned model state | Tests stronger continual learning | Harder to isolate memory from weight drift and interference |

## Suggested people to talk to

A memory/provenance reviewer should verify that only public observations enter
the retained trace. A continual-learning reviewer should check that the
shuffled condition is a true order ablation rather than a different prompt.

## Quiz

<details>
<summary>1. What is retained from training?</summary>

Only public action names and public event names, not hidden state or provider
responses.
</details>

<details>
<summary>2. Why use fresh Qwen instances for tests?</summary>

To ensure any difference comes from the explicit memory prompt rather than
undocumented state inside the model adapter.
</details>

<details>
<summary>3. What does shuffled memory test?</summary>

Whether temporal order carries useful strategy information beyond the same
set of memory items.
</details>

<details>
<summary>4. What would a positive result show?</summary>

Initial evidence that an auditable episodic summary transfers a strategy to
new generated missions; it would not prove autonomous self-improvement.
</details>

<details>
<summary>5. What remains required?</summary>

More training seeds, held-out families, interference tests, and comparison
with random-memory and fresh-copy baselines.
</details>