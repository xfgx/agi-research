# Qwen graph-certificate experiment

## Question

Can Qwen produce a compact, machine-checkable certificate for a problem that
is not judged by matching a researcher-supplied answer?

The evaluator generates an 18-vertex undirected graph from a hidden planted
3-coloring. The model receives only the edge list and must return 18 colors.
The planted coloring is not sent to the model and is not used for acceptance.
Any proper coloring is valid.

## Acceptance contract

The only acceptance rule is:

```text
len(colors) == 18
every color is one of {0, 1, 2}
for every edge (u, v): colors[u] != colors[v]
```

The local test first verifies that the generated instance is satisfiable using
the hidden planted coloring. The live evaluator then allows at most three
model attempts and two bounded transport retries per attempt. A rejected
candidate does not reveal the planted coloring or the verifier's hidden
state; the next attempt receives only the fact that the prior candidate was
rejected.

## Local verification

The deterministic generated instance has 18 vertices and 65 edges. Its
planted certificate passed the independent edge checker before the live call.
This checks the benchmark construction without giving the model an answer.

## Live Qwen result

The fresh Qwen-only run made two bounded API calls (one retry). Neither
returned the required structured certificate:

| Metric | Result |
| --- | ---: |
| Model | `stack:qwen3-5-397b-1` |
| API calls | `2` |
| Completed model attempts | `0` |
| Status | `invalid_model_response` |
| Certificate accepted | `false` |

The aggregate is
`artifacts/live_qwen_graph_certificate.json`. Raw responses and the API key
were not saved.

This is a protocol/provider result, not evidence that Qwen can or cannot
solve graph coloring. No capability or AGI claim is made. The important
property is that an invalid response cannot pass the certificate boundary.

To distinguish a schema issue from a model issue, the contract was simplified
to one plain comma-separated string (`colors_csv`) and the same bounded
experiment was repeated. The local parser again accepted the hidden planted
certificate, but Qwen still returned no structured function call after two
API calls:

| Metric | Simplified-schema result |
| --- | ---: |
| API calls | `2` |
| Completed model attempts | `0` |
| Status | `invalid_model_response` |
| Certificate accepted | `false` |

The aggregate is
`artifacts/live_qwen_graph_certificate_v2.json`. This makes the current
limitation more likely to be provider response availability or tool-call
transport than the array schema, but it still does not establish a model
capability failure.

## Easier difficulty rung

The source was then changed to a pre-registered easier rung: 12 vertices and
lower edge density. The earlier 18-vertex results remain immutable historical
controls; they are not mixed with this result. The local planted certificate
again passed the parser and edge checker. The fresh Qwen run is stored in
`artifacts/live_qwen_graph_certificate_v3.json`.

The 12-vertex run also returned no structured certificate after two bounded
API calls:

| Metric | Easier-rung result |
| --- | ---: |
| Vertices / edges | `12 / 26` |
| API calls | `2` |
| Completed model attempts | `0` |
| Status | `invalid_model_response` |
| Certificate accepted | `false` |

This is still not a capability failure: the Qwen smoke control on the same
endpoint completed 5/5 simple declarative-operation tasks with exact held-out
and execution checks. It shows that the certificate task needs a different
interaction design or more diagnosis before it can measure graph reasoning
rather than tool-call refusal.

## Free-form response control

The next interaction change keeps the verifier unchanged but accepts a normal
Qwen message as a proposal source when no function call is present. The
parser extracts only an exact-length comma-separated vector of 0/1/2 values;
all prose, extra values, and malformed output remain rejected. Raw message
text is not saved. This tests whether the previous failures were tool-call
format failures rather than graph reasoning, without weakening the effect or
certificate boundary.

The free-form control also ended `invalid_model_response` after two bounded
calls, with zero completed attempts. Thus the response did not contain either
the requested tool call or an exact 12-value color vector. The strict parser
did not admit anything.

| Metric | Free-form control |
| --- | ---: |
| API calls | `2` |
| Completed model attempts | `0` |
| Status | `invalid_model_response` |
| Certificate accepted | `false` |

Aggregate: `artifacts/live_qwen_graph_certificate_v4.json`.

## Response-shape diagnosis

The next run recorded only sanitized response metadata. The provider returned
two responses whose `output` item type was `reasoning`; there was no
`function_call`, no `message`, and no parseable 12-value vector. Increasing
the bounded output budget from 500 to 1200 tokens did not change this shape.
Searching the reasoning item transiently for the exact certificate also found
no vector.

The v5, v6, and v7 aggregates therefore all remain fail-closed:

| Control | API calls | Attempts | Accepted |
| --- | ---: | ---: | ---: |
| response-shape telemetry | 2 | 0 | false |
| output budget 1200 | 2 | 0 | false |
| reasoning-vector parser | 2 | 0 | false |

Only types and shapes are retained; reasoning text is not stored. This
isolates the current blocker as an interaction/provider response-shape issue,
not a verified graph-solving failure.

## Small-rung control

To test whether the response shape is tied to task difficulty, the same
verifier was rerun on a six-vertex, low-density graph. This is a separate
control, not a replacement for the 12- and 18-vertex results. The source
still accepts only a strict proper coloring; only the generated instance
size changed.

The small-rung live result succeeded:

| Metric | Result |
| --- | ---: |
| Vertices / edges | `6 / 8` |
| API calls | `1` |
| Completed model attempts | `1` |
| Certificate accepted | `true` |

Qwen returned a valid six-color-vector certificate in 9.3 seconds. The
independent edge verifier accepted it; the planted coloring was not needed
for acceptance. This is the first positive result in this graph family, but
it is only evidence of bounded certificate production at the 6×8 rung. It is
not evidence of open-ended graph reasoning or AGI.

Aggregate: `artifacts/live_qwen_graph_certificate_v8.json`.

## Three-seed transfer

The 6×8 result was not left as a single seed. The same source and verifier
were run on three independent graph seeds:

| Seed | Edges | Valid colorings | Random success | Qwen accepted |
| ---: | ---: | ---: | ---: | ---: |
| 2027 | 8 | 12 | 1.646% | yes |
| 2028 | 8 | 12 | 1.646% | yes |
| 2029 | 9 | 24 | 3.292% | yes |

Qwen accepted **3/3** certificates in one API call per seed. The random
baseline is an exact enumeration of all `3^6 = 729` color vectors, not a
model run. The aggregate is
`artifacts/live_qwen_graph_certificate_3seeds.json`; raw Qwen responses were
not stored.

This is modest but real transfer across independently generated graph
instances. It remains a bounded finite result: the 12×26 and 18×65 rungs are
not solved, and this does not establish open-ended reasoning or AGI.

## Eight-vertex scaling rung

The next pre-registered rung keeps the same certificate contract and raises
the graph to 8 vertices with moderate edge density. Results from the 6-, 12-,
and 18-vertex controls remain separate; no successful small-rung certificate
is reused as an answer for a larger graph.

Three new seeds produced:

| Seed | Edges | Valid colorings | Random success | Qwen accepted |
| ---: | ---: | ---: | ---: | ---: |
| 2030 | 12 | 36 | 0.549% | yes |
| 2031 | 16 | 12 | 0.183% | yes |
| 2032 | 10 | 48 | 0.732% | yes |

Qwen accepted **3/3** 8-vertex certificates. One seed used a retry
(`2` API calls); the others completed in one call. The random baseline is
again exact enumeration of all `3^8 = 6561` vectors. Aggregate:
`artifacts/live_qwen_graph_certificate_scaling_8.json`.

This is evidence of bounded scaling from 6 to 8 vertices on generated
instances. It is still not evidence of unbounded graph reasoning: the larger
12×26 and 18×65 rungs remain unresolved.

## Ten-vertex scaling rung

The next rung raises the instance to 10 vertices while retaining the same
strict certificate parser and independent edge verifier. Three new seeds are
used; their results are measured separately from all earlier rungs.

Results:

| Seed | Edges | Valid colorings | Random success | Qwen accepted |
| ---: | ---: | ---: | ---: | ---: |
| 2040 | 17 | 96 | 0.163% | yes |
| 2041 | 19 | 18 | 0.031% | yes |
| 2042 | 22 | 18 | 0.031% | yes |

Qwen accepted **3/3** 10-vertex certificates. Two seeds used one bounded
retry and one completed in a single call. The random baseline enumerated all
`3^10 = 59049` vectors exactly. Aggregate:
`artifacts/live_qwen_graph_certificate_scaling_10.json`.

This extends the finite scaling result from 6 to 8 to 10 vertices, with
successful certificates on nine independent graphs total. It is still a
bounded generated family, not open-world graph reasoning or AGI.

## Twelve-vertex recheck

The 12-vertex rung previously returned only `reasoning` items and no
certificate. After adding strict fallback parsing and response-shape
telemetry, it is rerun on three new seeds. These results test whether the
earlier failure was transient; the certificate verifier and acceptance rule
remain unchanged.

Results:

| Seed | Edges | Valid colorings | Random success | Qwen |
| ---: | ---: | ---: | ---: | ---: |
| 2050 | 18 | 414 | 0.077901% | rejected (`reasoning` only) |
| 2051 | 23 | 66 | 0.012419% | rejected (`reasoning` only) |
| 2052 | 24 | 24 | 0.004516% | accepted |

The recheck accepted **1/3** certificates. The first two again exhausted the
bounded response path with only `reasoning`; the third produced a valid
certificate in one call. Aggregate:
`artifacts/live_qwen_graph_certificate_scaling_12_recheck.json`.

This is the first positive 12-vertex result, but it also exposes a sharp
reliability drop from 10 vertices (3/3) to 12 vertices (1/3). The result is
evidence of a measurable difficulty boundary, not proof of general graph
reasoning or AGI.

## Fourteen-vertex scaling rung

The next rung raises the graph to 14 vertices with lower edge density. Three
new seeds are evaluated with the same strict certificate contract. Exact
proper-coloring counts are computed locally by backtracking for the random
baseline.

Results:

| Seed | Edges | Valid colorings | Random success | Qwen |
| ---: | ---: | ---: | ---: | ---: |
| 2060 | 25 | 108 | 0.00225801% | rejected (`reasoning` only) |
| 2061 | 31 | 12 | 0.00025089% | rejected (`reasoning` only) |
| 2062 | 27 | 48 | 0.00100356% | rejected (`reasoning` only) |

Qwen accepted **0/3** 14-vertex certificates. All three bounded runs
returned only `reasoning` items after two API calls. The exact local random
baseline used backtracking over the `3^14 = 4,782,969` possible vectors.
Aggregate:
`artifacts/live_qwen_graph_certificate_scaling_14.json`.

The finite scaling curve is now explicit: 6 vertices `3/3`, 8 vertices
`3/3`, 10 vertices `3/3`, 12 vertices `1/3`, and 14 vertices `0/3`.
This is a capability boundary for this interaction and model configuration,
not evidence of an AGI-level generalization failure in general.