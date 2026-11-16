# Open-ended typed capabilities

## Background

The earlier operation-discovery runtime could synthesize a new *expression*,
but its expression language was still a closed, small DSL. That is a useful
research control: it prevents a model from smuggling arbitrary Python into an
executor. It is not, however, the same as allowing the system to define a
new capability.

This change separates three things that are often conflated:

1. **A capability name** is invented by the model and is not inserted into a
   hand-written tool registry.
2. **A capability body** is a typed expression tree assembled from a small
   data-only kernel.
3. **An effect** is a separately granted capability. Pure computation has a
   default grant; world access does not.

> **Boundary:** “open-ended” here means that the set of named, verified
> capabilities is unbounded and the body can be composed at runtime. It does
> not mean arbitrary host-language code, unrestricted network access, or
> unbounded computation.

## Intuition

Suppose Qwen observes that `[3, -1, 2]` should become `[1, 2, 3]` after
taking absolute values and sorting. It may propose a new name such as
`absolute_sorted` and a body:

```json
{
  "op": "unary_seq",
  "fn": "sort",
  "arg": {
    "op": "unary_seq",
    "fn": "abs_each",
    "arg": {"op": "input"}
  }
}
```

No `absolute_sorted` function exists in the registry. The runtime type-checks
the tree, evaluates it in a bounded interpreter, tests withheld examples, and
only then records the name as admitted.

The same protocol rejects a proposal that requests `world.write` when only
`compute.pure` was granted. The model can describe a capability; it cannot
grant itself the effect required to use it.

## Code

`src/open_ended_typed.py` provides:

- a typed JSON AST with sequence, pairwise, map, filter, take, and concat
  kernels;
- a structural type checker and node/depth/size limits;
- an interpreter with bounded input and output sizes;
- `CapabilitySpec` for model-authored names and declared capabilities;
- `OpenEndedTypedRuntime.admit`, which requires training, held-out, and
  execution-audit agreement;
- `OpenEndedTypedRuntime.execute`, which rechecks the capability grant before
  running an admitted pure program.

The interpreter never calls `eval`, imports user code, accesses files, opens
network connections, creates processes, or invokes a model-supplied callable.
The kernel is intentionally small so that a later extension can add one
typed primitive at a time and test its resource and semantic contract.

This iteration adds parameterized elementwise kernels: `add_const`,
`mul_const`, and bounded `clamp`. A capability can therefore introduce a new
constant or composition at runtime without requiring a new registry entry or
a new Python function.

`evals/live_qwen_open_ended_typed.py` runs eight bounded calls to
`stack:qwen3-5-397b-1`. Qwen submits a new name, a typed body, and bounded
test inputs. The acceptance decision is local and the API key/raw responses
are not saved.

## Verification

Offline checks passed:

```text
tests/test_open_ended_typed.py
tests/test_self_test_runtime.py
py_compile for the runtime, evaluator, and tests
```

The live rerun used five Qwen calls after fixing a local checker bug found by
the first run. It admitted **2/5** proposals. Two accepted proposals passed
two training examples, one withheld example, and a separate execution audit.
Three proposals were rejected by the local typed parser. This is a measured
40% admission rate, not a capability claim; the rejections are useful
evidence that the current proposal interface still needs a better schema
prompt or a more ergonomic typed representation.

The parameterized-kernel follow-up used eight fresh bounded Qwen calls. It
admitted **2/8** proposals: one `clamp` capability and one pairwise
capability. The other six proposals were rejected by the local typed
admission path. The negative result matters: adding expressive kernels did not
by itself make the model reliably emit valid typed programs.

The next run added one bounded repair attempt after rejection, using only the
checker diagnostic and the original training examples. It admitted **7/8**
proposals in **12 API calls**; four tasks used the repair attempt, and three
were accepted on the first attempt. One task remained rejected because the
second proposal still used an unsupported typed node. This is evidence for a
useful feedback loop, not evidence that the checker should be weakened.

## What would count as AGI evidence

This runtime is not an AGI test by itself. A serious claim would require the
same agent to satisfy all of these on held-out worlds and task families:

- invent and verify capabilities outside the researcher-authored task
  templates;
- transfer them across genuinely different representations and domains;
- formulate its own falsifiable goals from model uncertainty;
- maintain a persistent world model and recover from failed plans;
- improve its own search strategy under a fixed resource budget;
- beat random, heuristic, fresh-copy, and ablated baselines;
- retain capability without catastrophic interference;
- operate for long horizons with no hand-written task-specific repair rules;
- preserve the safety and authorization boundary while doing all of the above.

No single pass rate on this DSL can establish those properties.

For manual QA:

1. Run the offline tests.
2. Change a body to an unknown operation and confirm `proposal_rejected`.
3. Add `world.write` to a pure proposal and confirm
   `capability_grant_denied`.
4. Run the live evaluator with a bounded API key and inspect only the
   aggregate JSON artifact.
5. Confirm that the artifact reports `sandbox_removed: false`,
   `api_key_printed: false`, and `raw_responses_saved: false`.

## Alternatives

### Execute model-generated host-language code

| Pros | Cons |
| --- | --- |
| Maximum surface area immediately | Unsafe by default; difficult to type-check, bound, or reproduce |
| Familiar programming model | Turns a proposal into an execution authority |

### Keep a fixed operation registry

| Pros | Cons |
| --- | --- |
| Simple and easy to audit | New capabilities require hand-written registry work |
| Strong operational predictability | Does not test runtime capability invention |

The typed data-only kernel is a compromise: it expands the capability
language without handing the model an ambient effect channel.

## Suggested people to talk to

- A runtime-safety engineer can review the AST validator, denial behavior, and
  resource limits.
- A programming-languages researcher can review whether the type system and
  kernel are expressive enough for meaningful synthesis without becoming an
  untyped escape hatch.
- An evaluation researcher can review whether the held-out and execution
  splits measure generalization rather than memorization.

## Quiz

<details>
<summary>1. What is actually new at runtime?</summary>

A. Qwen can execute arbitrary Python.  
B. Qwen can invent a capability name and typed body that is admitted without
   a pre-written registry entry. **Correct.**  
C. Qwen can grant itself `world.write`.

The name and composition are open-ended; host effects remain mediated.
</details>

<details>
<summary>2. Why is a type check not enough for admission?</summary>

A. A well-typed program can still fail withheld examples. **Correct.**  
B. Types reveal the hidden world state.  
C. Types automatically prove AGI.

Typing constrains shape; held-out and execution checks test behavior.
</details>

<details>
<summary>3. What happens when a proposal requests an ungranted effect?</summary>

A. The runtime silently grants it.  
B. The runtime executes only the pure part.  
C. Admission fails with `capability_grant_denied`. **Correct.**

The proposal does not get to change its own authority.
</details>

<details>
<summary>4. Why is the interpreter data-only?</summary>

A. To make arbitrary model code impossible to execute through this path.
**Correct.**  
B. To prevent any new capability names.  
C. To replace held-out testing.

The interpreter is the safety boundary, not the intelligence claim.
</details>

<details>
<summary>5. What does the 2/8 parameterized-kernel result establish?</summary>

A. AGI has been created.  
B. A bounded Qwen proposal path produced two locally verified typed
   capabilities in eight calls. **Correct.**  
C. The grammar is no longer limited in every sense.

The result demonstrates a working experiment and exposes remaining proposal
interface limitations; it does not establish general intelligence.
</details>