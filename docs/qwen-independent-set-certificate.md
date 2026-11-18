# Qwen exact optimization certificate

## Task

The topological-order experiment tested a feasibility certificate. This
experiment changes the graph semantics again: Qwen must return a maximum
independent set of a 12-vertex undirected graph.

The model receives the edge list but not the exact optimum. It returns a
12-character bit vector. The local verifier independently:

1. checks the vector shape;
2. checks that no selected pair is an edge;
3. computes the exact optimum by enumerating all `2^12` vertex subsets;
4. accepts only if the submitted set has the exact optimum cardinality.

## Results

| Seed | Edges | Exact optimum | Qwen result |
| ---: | ---: | ---: | --- |
| 4001 | 26 | 5 | invalid response |
| 4002 | 22 | 5 | invalid response |
| 4003 | 19 | 6 | invalid response |

All three runs made two bounded API calls and completed zero model attempts.
The provider returned no parseable independent-set certificate. Aggregate:
`artifacts/live_qwen_independent_set_transfer.json`.

## Interpretation

This is a negative protocol/capability result for this task at this
difficulty. Unlike the coloring tests, no certificate was accepted. It does
not show that Qwen cannot solve maximum independent set in general, but it
does show that the current interaction and bounded budget did not establish
transfer from graph feasibility to exact graph optimization.

The exact optimum was used only by the local verifier and was not included in
the model prompt. Raw model responses and API keys were not stored.

## Easier optimization rung

To separate optimization difficulty from a protocol defect, the same
acceptance contract is rerun on 8-vertex graphs. The exact optimum remains
hidden from Qwen and is still computed by exhaustive local enumeration.

Results:

| Seed | Edges | Exact optimum | Qwen |
| ---: | ---: | ---: | --- |
| 4010 | 7 | 5 | accepted |
| 4011 | 8 | 5 | accepted |
| 4012 | 10 | 4 | rejected (`invalid_model_response`) |

Qwen accepted **2/3** exact certificates. The first two completed in one
bounded call; the third exhausted two calls without a parseable bit vector.
Aggregate: `artifacts/live_qwen_independent_set_scaling_8.json`.

This creates a finite optimization curve: 8 vertices `2/3`, 12 vertices
`0/3`. It is evidence of a measurable difficulty boundary, not a claim of
general optimization or AGI.