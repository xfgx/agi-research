# Representation discovery through distinguishing interventions

## Background

The earlier runtime was good at refusing unsupported actions, but refusal alone
does not change the agent's model of the world. This experiment makes a
different question explicit: can an agent discover a compact variable when two
publicly identical situations require different follow-up actions?

The experiment has three surface families. A door world uses `pull_test` and
`open`/`seal`; a power world uses `toggle_test` and `activate`/`deactivate`;
a network world uses `handshake_test` and `connect`/`disconnect`. Within each
family, the initial observation is identical for two hidden regimes. The probe
produces a consequence bit, and exactly one follow-up action succeeds. The
evaluator exposes no hidden regime to the learner.

> **Definition — discovered representation:** a data-only function of public
> consequences that predicts an intervention's consequences and remains useful
> after the surface vocabulary changes.

## Intuition

If a fixed representation sees only `appearance=unchanged`, it cannot know
which branch to choose. More search over that representation cannot recover
the missing distinction. A probe creates a new public consequence. The learner
can then propose a variable such as “the last intervention's boolean outcome”
instead of memorising `door` or `power`.

The local transfer example is deliberately small:

```text
door training:    released=false -> candidate 1; released=true -> candidate 0
network test:     linked=false -> candidate 1; linked=true -> candidate 0
```

The field names and action names differ. The generic variable is the same
causal role, so it can transfer.

The next adversarial family requires composition rather than a single atom.
Its target is true only when the probe event is `intervention` **and** the
single boolean consequence is true.  The held-out family renames `linked` to
`energized`.  An event-only or boolean-only rule reaches 3/4 on the factorial
test; the conjunction reaches 4/4.

## Code

`src/representation_discovery.py` contains four parts:

1. `HiddenRegimeWorld` creates two surface families with the same hidden
   causal structure.
2. `RepresentationLearner` enumerates a bounded, data-only concept language
   and selects a concept by predictive accuracy.
3. `select_distinguishing_probe` chooses an action whose predicted
   consequences disagree across competing explanations.
4. `parse_concept` accepts only a bounded data-only expression language
   (`and`, `or`, `not`, event equality, and boolean observations).  It never
   evaluates model-authored Python.

The Qwen evaluator receives only door traces and proposes a structured
concept plus probe. It is never allowed to submit executable code:

```text
submit_representation_proposal(
  probe_action,
  concept.expression,
  concept.true_candidate
)
```

The local verifier evaluates that proposal on the renamed power family. The
proposal cannot change the runtime or bypass the effect boundary.

## Verification

Offline result:

| Method | Correct on power transfer |
| --- | ---: |
| Fixed representation | 2/8 |
| Memory-only baseline | 2/8 |
| Random experiment | 4/8 |
| Discovered generic representation | **8/8** |

The Qwen live test used one bounded request with
`stack:qwen3-5-397b-1`. Qwen selected the valid distinguishing probe and
proposed `last_boolean_value(probe)`. It achieved 4/4 on the door training
traces and 4/4 on the renamed network family. This is one small structured
proposal, not evidence of AGI or open-ended concept formation.

The next adversarial check removes the operator list from the Qwen prompt and
adds a noisy network family whose probe contains two boolean fields. The
generic concept must abstain because the observation is ambiguous; a
field-specific shortcut is not counted as a safe transfer. Unsupported
operators are rejected by the independent parser rather than executed.

Result of the adversarial Qwen run:

| Check | Result |
| --- | ---: |
| Valid distinguishing probe | yes |
| Door training | 4/4 |
| Network transfer | 4/4 |
| Noisy-network abstentions | 4/4 |

This is stronger evidence than the first transfer run because the proposal
was not given an operator list and was tested on both a renamed family and an
ambiguous observation. It is still one bounded proposal in a researcher-built
concept language, not open-ended intelligence.

The composition extension was then checked locally on the new factorial
family:

| Method | Composed held-out family |
| --- | ---: |
| Event-only atom | 3/4 |
| Boolean-only atom | 3/4 |
| Discovered conjunction | **4/4** |

The bounded Qwen composition call did **not** produce a parseable proposal
(`status=invalid_model_response`, one API call).  This is a negative live
result, not a hidden success: the verifier kept the proposal out of the
runtime because the model did not emit the accepted declarative form.  It
shows that the current Qwen prompt/protocol does not yet support reliable
open-ended composition, even though the independent local mechanism does.

As a controlled protocol ablation, a second one-call Qwen run exposed the
syntax of the bounded expression type contract while withholding the answer
and the concrete boolean field name. Qwen then proposed:

```text
and(event_is(probe, 'intervention'), last_boolean_value(probe))
```

It passed the independent checks: valid probe, training 4/4, renamed
`composed_power` transfer 4/4, and noisy-network abstention 4/4. This recovers
a live result, but the interpretation is deliberately narrower: because the
verifier grammar was disclosed, this is evidence of model-guided composition
under a typed interface, not evidence of open-ended operator invention. The
first failed protocol and this repaired protocol both remain in the record.

The next semantic-node experiment replaced the boolean consequence with a
numeric observation. The target required `event_is(intervention)` together
with a positive numeric magnitude, while the held-out families renamed
`level` to `reading` and `availability`. A third `composed_analog` family
also used unseen negative and positive magnitudes. Across all three held-out
families, event-only scored 11/14, numeric-only scored 10/14, and the
composed representation scored 14/14.

A separate one-call Qwen run used the same typed-interface discipline and
proposed `and(event_is(probe, 'intervention'), last_number_gt(probe, 0))`.
It passed training 4/4, transfer 14/14 across all three held-out families
including the unseen-value analog family, and abstained on an ambiguous
observation containing two numeric fields. The threshold `0` is
different from the local learner's midpoint `0.5` but is extensionally valid
for the observed support. This is evidence that Qwen can compose a new
numeric semantic node under a typed contract; it is not evidence that Qwen
invented an unrestricted operator or that the system is AGI.

Run locally:

```bash
PYTHONPATH=src python evals/representation_discovery_benchmark.py
PYTHONPATH=src python tests/test_representation_discovery.py
```

For live verification, supply the permitted API key only through the
environment and inspect aggregate fields in
`artifacts/live_qwen_representation_discovery_composition.json` and
`artifacts/live_qwen_representation_discovery_composition_v2.json`, plus
`artifacts/live_qwen_numeric_representation.json`. Raw responses and keys
must remain absent.

## Alternatives

| Alternative | Pros | Cons |
| --- | --- | --- |
| Fixed state labels | Simple and easy to score | Cannot discover a missing distinction |
| Large history/context | Requires no explicit concept language | Can memorise episodes and does not test transferable variables |
| Generic concept synthesis (this change) | Tests representation change and transfer directly | The concept language is still small and researcher-designed |

## Suggested people to talk to

A causal-representation researcher should review whether the power family
really changes surface form without leaking the hidden regime. A runtime
security reviewer should inspect the proposal parser and confirm that the
concept cannot execute code or mutate the world.

## Quiz

<details>
<summary>1. Why can fixed representation not solve the task?</summary>

Because both regimes produce the same initial public observation, so a
deterministic policy over that observation cannot select different actions.
</details>

<details>
<summary>2. What makes the probe useful?</summary>

Its consequences differ between competing explanations. A probe whose
predictions agree provides no information about the distinction.
</details>

<details>
<summary>3. Why is the power family a transfer test?</summary>

It renames both the actions and the boolean payload field while preserving the
causal role of the intervention outcome.
</details>

<details>
<summary>4. What does the Qwen result establish?</summary>

The earlier Qwen run establishes one bounded structured proposal that passed
an independent held-out transfer check. The composition follow-up did not
produce a valid proposal, so it does not establish reliable open-ended
composition or AGI.
</details>

<details>
<summary>5. What would falsify the mechanism?</summary>

If the composed concept failed on a new family, or if a fixed/history-only
baseline matched it at equal information and budget, the claimed mechanism
would lack evidence. The failed Qwen parse showed that the live interface
needed a typed-contract iteration; the repaired run is stronger evidence for
composition, but it does not test operator invention.
</details>