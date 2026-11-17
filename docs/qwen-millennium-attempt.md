# Qwen attempt at a Millennium Prize problem

## Request

The live Qwen model was asked to attempt the Riemann Hypothesis:

> Every non-trivial zero of the analytically continued Riemann zeta function
> has real part `1/2`.

The prompt explicitly required one of four outcomes:

- a rigorous proof;
- a counterexample;
- an explicit rigorous gap;
- an honest inability to solve.

It also prohibited treating heuristics, numerical checks, citations, or
unproved lemmas as a proof.

## Result

One bounded request was sent to Qwen
`stack:qwen3-5-397b-1`.

| Field | Result |
| --- | --- |
| API calls | 1 |
| Status | completed |
| Model outcome | `cannot_solve` |
| Structured argument length | 2059 characters |
| Verification obligations listed | 7 |
| Formal verification | not available |
| Claim accepted | **false** |

Qwen did not claim to solve the Riemann Hypothesis. The evaluator records the
attempt as a protocol result only; it does not treat the model's prose as a
proof.

## Why the `N` limit was not simply removed

The finite sequence length in the earlier combinatorics benchmark was an
artificial task parameter and has now been bypassed by a theorem-level task.
The execution boundary itself remains bounded: the API call has a timeout,
the returned proposal has a size limit, and raw responses are not retained.
Removing those limits would not create AGI; it would only make the experiment
unreproducible and resource-unbounded.

## Limitation

The project has no independent formal prover for analytic number theory, so
even a model-labelled `rigorous_proof` would remain unaccepted until checked
by a suitable proof assistant or independent mathematical review. This run
therefore provides no evidence that Qwen solved the problem and no AGI claim.

Aggregate artifact:
`artifacts/live_qwen_millennium_attempt.json`.