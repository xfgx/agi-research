# Stage 19 — safe declarative candidate schemas

## Background

A fixed local DSL cannot test whether a system can encounter a new task
family. The tempting next step is to let a model return code for a new family.
That would turn the evaluator into an execution surface and would make any
benchmark result unsafe and hard to interpret.

This stage takes the safer middle path: the model may propose **data** — a
family name, an input type, and a sequence of operation identifiers — but it
cannot define executable operations. Identifiers are resolved only against a
trusted registry owned by the evaluator.

## Intuition

The candidate is treated like an untrusted network message. The validator
checks the complete shape, size, identifier allowlist, pipeline typing, and
bounded depth before a candidate becomes an internal object. Unknown fields
and code-shaped fields are rejected rather than ignored.

For example, `uppercase_text -> reverse_text` is valid because both operations
are registered and the first returns `text`. `reverse_text -> swap_record` is
rejected because the types do not compose. A field containing Python, shell,
JavaScript, imports, URLs, or `$ref` is rejected even if the rest of the JSON
looks valid.

## Code

`src/candidate_schema.py` contains:

- `parse_candidate_json`, with a UTF-8 size limit and strict JSON parsing;
- `TrustedOperation`, the only bridge to executable local behavior;
- `validate_candidate`, which is fail-closed on extra fields, unknown
  operations, invalid names, excessive depth, and type mismatches;
- `default_registry`, a small trusted registry for the local experiment.

No `eval`, `exec`, dynamic import, subprocess, URL fetch, or model-provided
callable is used.

## Verification

Run:

```text
python -m compileall -q src tests
python - <<'PY'
import sys
sys.path.insert(0, "src")
from candidate_schema import default_registry, validate_candidate
candidate = {"name": "new_text_family", "input_type": "text", "target": ["uppercase_text", "reverse_text"]}
assert validate_candidate(candidate, default_registry()).output_type == "text"
PY
```

Negative tests cover malformed JSON, oversize payloads, unknown operations,
wrong-type compositions, arbitrary extra fields, and code-like fields.

## Limitations

This is a safety and evaluation boundary, not a general task-discovery
solution. The trusted registry remains finite, and the current stage does not
claim that a model can invent useful primitives or ground them in the physical
world. The next experiment should place the same validator in front of
independently implemented environments and measure whether proposed schemas
transfer without evaluator-specific leakage.
