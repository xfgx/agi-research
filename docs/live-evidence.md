# Live evidence collection

## Background

The earlier live replay used text containing JSON. That is useful for testing
the parser, but it mixes two measurements: whether a model can solve the task
and whether it obeys a textual output convention.

This stage moves the arithmetic trace experiment to the Responses API's native
function-call item. The model must emit one registered `calculator` call. The
expression is verified by the local restricted interpreter before it is
allowed to teach `VersionSpace`.

## Hypothesis

If the policy can produce grounded native traces, then a fixed sample of
model-generated examples should be enough to test whether operator-scoped
VersionSpace generalizes to held-out operands and paraphrases without false
admissions.

The experiment is intentionally asymmetric:

- the model supplies the executed expression;
- the local interpreter supplies the ground truth and verification;
- the local VersionSpace decides whether the trace is admissible;
- the model never decides that its own output is verified.

## Protocol

`evals/live_evidence.py` generates a deterministic set of multiplication and
addition tasks. The default is 200 tasks per operator, with alternating
symbolic and worded forms. The runner:

1. sends one bounded request with a native calculator tool;
2. accepts exactly one `function_call` named `calculator`;
3. rejects text-protocol output, multiple calls, unknown tools, and extra
   arguments;
4. evaluates the proposed expression locally with resource bounds;
5. teaches only from a locally verified result;
6. reports aggregate counts, latency, cost, and held-out predictions.

Transient HTTP failures have a fixed retry budget. Raw responses and API
credentials are never written to the repository.

## Verification

The offline tests verify the strict native-call boundary. The live run should
be executed explicitly with a bounded sample:

```text
ADAPTION_API_KEY="$(cat /path/to/key)" \
LIVE_EVIDENCE_N=200 \
PYTHONPATH=src:evals \
python evals/live_evidence.py
```

The expected evidence for the core hypothesis is not merely high accuracy. It
is:

- high `verified / rows` for both operators;
- no teaching from unavailable or unverified rows;
- correct held-out multiplication and addition predictions;
- no false admission on a cross-operator task;
- a recorded cost and latency budget.

## Observed bounded replay

Three bounded batches were run against `stack:deepseek-v4-flash-1` using native
function calls. Across 800 requested rows:

- multiplication: 228 verified native traces;
- addition: 235 verified native traces;
- 463 verified traces in total;
- 337 rows unavailable, all observed as HTTP `429`;
- 0 schema-valid but locally incorrect traces;
- held-out predictions were `391`, `44`, `40`, and `40` for the four
  multiplication/addition checks;
- reported API cost was about `$0.1071`.

The local gate learned only from the 463 verified rows. It produced the
expected multiplication and addition holdouts, while the native-call boundary
rejected text-protocol output in offline tests. This demonstrates that native
tool traces can supply enough grounded evidence for this narrow gate without
using the model's own prose as a verifier.

The batches reused the deterministic task generator seed, so this is not a
claim of 800 distinct semantic tasks. The verified rows are independent API
responses, while task diversity remains a follow-up requirement. The 429 rows
are unavailable measurements, not safe refusals or model failures.

## Limitations

Two hundred examples per operator can establish behavior for this narrow
arithmetic distribution, not general intelligence. The task generator is
still hand-designed, the local arithmetic oracle is exact, and the model is
not asked to invent the task semantics. A stronger follow-up must use sealed
task families and compare active evidence acquisition with passive replay at
equal cost.