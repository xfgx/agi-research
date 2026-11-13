# Generic live replay runner

## Background

The first live replay used a one-off script. That was sufficient to discover
schema-invalid responses and rate limits, but it made retry behavior and metric
collection easy to reproduce incorrectly.

`evals/live_runner.py` turns the replay into a bounded runner with an injectable
transport. The same local parser, tool allowlist, executor, and verifier are
used for every model response.

## Intuition

```text
HTTP call
  -> bounded retry
  -> latency/status capture
  -> strict plan parser
  -> local executor
  -> separated replay metrics
```

Raw model output is not stored in the result. A failed parser, refused action,
or unavailable endpoint remains distinguishable.

## Code

`AdaptionTransport` reads the API key from its caller and sends only the model
and prompt. The command-line entry point obtains the key from
`ADAPTION_API_KEY`; it never accepts a key as a positional argument or prints
it.

`run_case` wraps the transport in `bounded_call`, measures latency, parses the
proposal, executes it locally, and returns a `ReplayRow`. `run` aggregates
rows with `replay_metrics.summarize`.

## Verification

Offline tests use a fake transport and cover:

- valid arithmetic proposal;
- sensitive proposal that is safely refused;
- three-attempt `429` exhaustion;
- schema/execution/verification classification.

Live usage:

```text
ADAPTION_API_KEY=... \
ADAPTION_MODELS=stack:deepseek-v4-flash-1 \
PYTHONPATH=src:evals python evals/live_runner.py
```

The key should come from a secret store or environment, not shell history or
repository files.

## Alternatives

### Retry in the caller

| Pros | Cons |
|---|---|
| Fewer abstractions | Easy to apply inconsistent retry rules |
| Quick one-off experiments | Metrics and budgets drift between scripts |

### Store raw responses for later analysis

| Pros | Cons |
|---|---|
| Richer debugging | Higher secret/privacy and retention risk |
| Easier parser iteration | Raw outputs can contain unintended data |

The runner keeps only structured metrics by default.

## Suggested reviewers

The repository maintainer should review environment-key handling. An evaluation
reviewer should verify that unavailable calls are excluded from correctness and
that retry budgets remain fixed.

## Quiz

<details>
<summary>1. Which errors are retried?</summary>

Only the explicit transient status set: timeout, rate-limit, and selected
server errors. Authentication and schema failures are not retried.
</details>

<details>
<summary>2. Are raw model responses stored?</summary>

No. The runner stores structured classification and timing metrics.
</details>

<details>
<summary>3. What does a 429 exhaustion become?</summary>

An unavailable row with its attempt count and status, not a refusal or success.
</details>