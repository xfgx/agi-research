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