# Stage 33–34 — Self-generated modules from verified experience

## Background

A fixed module router can select `memory`, `workspace`, `reasoning`, or
`verification`, but those capabilities are still designed by the developer.
That is useful conditional computation, not learning a new ability.

Stage 33 adds a constrained skill lifecycle. A completed agent episode becomes
an `Experience`. A compiler turns that experience into a declarative
`GeneratedModule` containing routing tags, an instruction, a colour label, and
the exact tools observed in the episode. It never produces Python, shell, or
new executable permissions.

The generated candidate starts in `pending`. Only an independent verifier can
move it into the active library. Failed verification moves it to quarantine.
The library is persisted atomically as JSON, so a process restart does not
silently discard the admission decision.

> **Definition — self-generated module:** a declarative, non-authoritative
> description compiled from a successful episode and activated only after
> independent held-out checks pass.

## Intuition

Suppose the agent successfully remembers a fact and retrieves it. The system
can extract the observed procedure:

```text
remember → recall
```

It compiles a new skill with a new identity and tags such as `memory`,
`remember`, and `recall`. The verifier then tests paraphrased, unseen goals:

- save a project rule as a fact and fetch it later;
- store a constraint, then retrieve it.

The verifier uses a fresh local memory implementation. It does not ask the
same model to grade its own answer and it does not accept a candidate merely
because its prompt sounds plausible.

## Code

`ModuleCompiler` accepts only successful experiences and rejects malformed
procedures. `GeneratedModule.allowed_tools` is derived from observed action
names; it cannot introduce an unregistered tool. `IndependentModuleVerifier`
requires a non-empty held-out set, checks that the candidate activates on the
new goals, checks tool scope, and calls an independently supplied runner.

`ModuleLibrary` has three explicit states:

- `pending`: generated but not trusted;
- `verified`: admitted after every independent case passed;
- `quarantined`: rejected or conflicting candidate.

The existing `ModuleRouter` can receive verified modules alongside the base
modules. This makes activation observable: the live report includes the
candidate name, colour, tool scope, verification result, and transfer routing.

Stage 34 adds a typed abstract operation to the candidate. A live
`sort_numbers` experience over comma-separated text compiles to the abstract
operation `sort_sequence`. The independent verifier executes that operation
over pipe-delimited text with a separate parser and renderer. The generated
module therefore carries a constrained transferable procedure, not just a
keyword list.

## Verification

### Local checks

Passed direct tests cover:

- compilation from a successful episode;
- rejection of failed experiences;
- transfer to two paraphrased held-out memory tasks;
- persistent save/reload of an admitted module;
- quarantine when an independent case fails;
- strict module schema decoding;
- conflict handling;
- no activation outside the registered module set.

### Bounded live check

One live Adaption run supplied only the experience. The model completed:

```text
remember → recall
```

The local compiler created candidate `skill_083ca7d855`, assigned colour `violet`,
and restricted its tool scope to `remember` and `recall`. A separate local
verifier passed both held-out cases, and the candidate was admitted. On the
first paraphrased case the router activated the generated skill alongside the
base `memory` module.

This is real evidence for a narrow **experience → candidate → independent
verification → admission → transfer-routing** pipeline. It is not evidence of
open-ended skill invention, because the current compiler uses a constrained
schema and the held-out runner is still a small task family.

### Stage 34 live transfer

The next live run used a new work type rather than memory:

```text
live experience:  sort_numbers("3,1,2") → "1,2,3"
abstract skill:  sort_sequence
held-out input:  "9|2|7" → "2|7|9"
                 "4|1|3" → "1|3|4"
```

The live model selected `sort_numbers` once and completed. The local compiler
created `skill_adb651123c` with colour `orange` and abstract operation
`sort_sequence`. A separate pipe-based implementation passed both independent
cases, and the generated skill was admitted and activated for a paraphrased
pipe-sequence goal.

This is stronger than routing-only transfer because the operation was actually
executed on a different representation. It remains a narrow, explicitly
registered primitive: the agent did not invent a new algorithm or prove
general transfer.

## Alternatives

### Let the model generate executable code

| Pros | Cons |
|---|---|
| More expressive skills and potentially faster adaptation | Converts model output into an execution and supply-chain boundary |
| Can represent algorithms not anticipated by the developer | Requires sandboxing, resource limits, code review, rollback, and much stronger provenance |

The current stage intentionally chooses declarative modules. Code generation
can be a later experiment only behind a separate sandbox and approval gate.

### Store every successful episode as a skill

| Pros | Cons |
|---|---|
| Higher recall and almost no compiler policy | Memorizes accidental correlations and rapidly fills memory with unverified rules |
| Simple implementation | Makes false transfer and interference likely |

The pending/verified/quarantined lifecycle is slower but preserves the
fail-closed invariant.

## Suggested people to talk to

Review this stage with someone responsible for model evaluation and someone
responsible for permissions or sandboxing. The first should challenge whether
held-out cases really differ from the source episode; the second should verify
that a generated module cannot smuggle in a new tool or external effect.

## Quiz

<toggle heading="h3">1. Why is a generated module not immediately activated?

A. The model must approve itself.

B. It must pass independent held-out verification first.

C. Colours are assigned only after a live API call.

**Answer: B.** The candidate remains pending until an independent verifier passes every case.
</toggle>

<toggle heading="h3">2. What can `allowed_tools` do?

A. Grant any tool named by the model.

B. Record the tools observed in the source episode; it cannot create new tools.

C. Disable the safety gate.

**Answer: B.** Tool scope is derived from the episode and checked against the registered runtime.
</toggle>

<toggle heading="h3">3. What does the held-out runner protect against?

A. It prevents the compiler from grading its own prompt text.

B. It guarantees AGI.

C. It removes the need for a model.

**Answer: A.** An independent runner provides a separate execution oracle for the narrow capability being tested.
</toggle>

<toggle heading="h3">4. What does the live result establish?

A. Open-ended self-improvement across arbitrary domains.

B. A bounded experience-to-module lifecycle worked for a memory procedure.

C. Access to hidden transformer neurons.

**Answer: B.** The experiment verifies the lifecycle, not general skill invention or internal neuron control.
</toggle>

<toggle heading="h3">5. Why is quarantine explicit?

A. Rejected or conflicting candidates must not become active through a later lookup.

B. It improves colour diversity.

C. It makes the model more creative.

**Answer: A.** Quarantine records rejection and prevents accidental re-admission of untrusted candidates.
</toggle>
