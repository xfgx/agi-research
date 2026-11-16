# Self-testing hypotheses

## Background

The operation-discovery runtime let Qwen propose a declarative operation, but
the tests were supplied by the experiment. A stronger loop gives the model two
responsibilities: formulate a hypothesis and choose inputs intended to falsify
it. The runtime still owns admission and effects; a model cannot certify its
own proposal.

This extension asks Qwen for an expression and a bounded set of test inputs.
The runtime checks that the tests are well-formed, measures whether they
separate the proposal from nearby typed alternatives, then runs independent
held-out examples and a separate execution audit.

> **Boundary:** choosing tests inside a finite DSL is scientific active learning,
> not open-ended scientific discovery. The DSL and independent checks remain
> researcher-defined.

## Intuition

A weak learner says:

```text
fit the examples and stop
```

A stronger learner says:

```text
this is my hypothesis;
these inputs would distinguish it from plausible alternatives;
now expose me to data I did not choose
```

The runtime does not accept the hypothesis merely because the model supplied
an `expected` flag. It computes predictions itself, checks separation from
other typed programs, verifies held-out data, and finally runs a separate audit
input.

## Code

`src/self_test_runtime.py` adds:

- `SelfTestProposal`, containing a declarative expression and bounded test
  inputs;
- a typed parser and interpreter inherited from the safe operation algebra;
- a local search over nearby alternatives to measure test separation;
- independent held-out verification and execution audit;
- an admission store that exposes only accepted programs.

`evals/live_qwen_self_tested_operations.py` uses a strict function schema and
asks Qwen for both fields. Raw responses and credentials are not persisted.

## Verification

Local tests passed for accepted hypotheses, rejected empty test sets, and the
unadmitted execution boundary.

### Live Qwen result

A bounded Adaption run used only `stack:qwen3-5-397b-1`, one call per task:

| Task | Decision | Tests chosen | Alternatives separated | Held-out | Audit |
|---|---|---:|---:|---:|---|
| adjacent difference | admitted | 3 | 3 | pass | pass |
| adjacent sum | admitted | 3 | 3 | pass | pass |
| sorted unique | admitted | 3 | 3 | pass | pass |
| positive sorted | quarantined | 0 | 0 | parse failure | not run |
| reverse unique | admitted | 3 | 3 | pass | pass |

Aggregate: **4/5 hypotheses admitted**, one malformed proposal quarantined, five
API calls, and no proposal received authority to bypass local verification.
The accepted hypotheses each supplied three self-selected inputs that separated
them from at least three nearby typed alternatives.

This is a real result for model-generated falsification tests. It is not a claim
of AGI: the program language, alternative search, held-out distribution, and
audit contract are still fixed by the experiment.

## Alternatives

| Approach | Advantages | Disadvantages |
|---|---|---|
| Researcher-selected tests only | Stronger control and easy reproduction | Does not measure whether the model can seek disconfirming evidence |
| Trust model-selected tests | Simple and flexible | Lets the model hide weak or malformed tests |
| Model-selected tests plus independent separation and hold-out gates | Measures hypothesis/test formation while retaining fail-closed admission | The finite DSL and alternative search constrain what counts as a test |

## Suggested people to talk to

A program-synthesis researcher can review whether the alternatives are genuinely
nearby hypotheses. A statistics or active-learning researcher can review test
selection and the risk of treating one held-out batch as certainty.

## Quiz

<details>
<summary>1. What did Qwen generate in this experiment?</summary>

Both a declarative operation hypothesis and a bounded set of inputs intended to
falsify that hypothesis.
</details>

<details>
<summary>2. Why is model-provided expected output not trusted?</summary>

The runtime computes predictions and obtains independent held-out/audit
outcomes. The model cannot self-certify.
</details>

<details>
<summary>3. Why was one proposal quarantined?</summary>

Its expression proposal could not be parsed under the safe DSL, so it never
reached execution or memory admission.
</details>

<details>
<summary>4. What does alternatives_separated measure?</summary>

Whether the model's selected inputs distinguish its proposal from nearby typed
programs in the bounded search space.
</details>

<details>
<summary>5. What would make this closer to open-ended autonomy?</summary>

A broader independently generated observation distribution, partially hidden
semantics, self-generated goals, and safe operation synthesis beyond a fixed
researcher-authored DSL.
</details>
