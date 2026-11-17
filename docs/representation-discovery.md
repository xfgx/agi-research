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

## Code

`src/representation_discovery.py` contains three parts:

1. `HiddenRegimeWorld` creates two surface families with the same hidden
   causal structure.
2. `RepresentationLearner` enumerates a bounded, data-only concept language
   and selects a concept by predictive accuracy.
3. `select_distinguishing_probe` chooses an action whose predicted
   consequences disagree across competing explanations.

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

Run locally:

```bash
PYTHONPATH=src python evals/representation_discovery_benchmark.py
PYTHONPATH=src python tests/test_representation_discovery.py
```

For live verification, supply the permitted API key only through the
environment and inspect aggregate fields in
`artifacts/live_qwen_representation_discovery.json`. Raw responses and keys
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

It establishes one bounded structured proposal that passed an independent
held-out transfer check. It does not establish open-ended concept invention
or AGI.
</details>

<details>
<summary>5. What would falsify the mechanism?</summary>

If the generic concept failed on a new family, or if a fixed/history-only
baseline matched it at equal information and budget, the claimed mechanism
would lack evidence.
</details>