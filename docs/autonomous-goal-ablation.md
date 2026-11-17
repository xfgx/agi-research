# Autonomous goal-selection ablation

## Background

An agent that merely follows a researcher-selected target has not shown
autonomous curriculum formation. The existing withheld-world runtime exposes
consequences but keeps the hidden state private. `MailboxWorld` and
`BalanceWorld` each publish a small set of possible goals, while success is
scored only by an evaluator after the episode.

This experiment isolates one question: does allowing Qwen to choose among the
public candidates help relative to choosing a target with a deterministic
seeded-random baseline? It does not yet test open-ended goal invention.

> **Boundary:** a goal-selection win is evidence about one policy decision, not
> evidence of AGI. The vocabulary, worlds, and success predicates remain
> researcher-authored.

## Intuition

Both conditions receive the same action interface and the same ten-step budget.
The self-goal condition spends one model call to select a target and then acts
towards it. The control condition selects a target randomly and uses the same
Qwen action policy afterwards. If the self-goal condition wins repeatedly on
withheld mechanics, that is evidence that the selector uses observable
context rather than merely benefiting from a different action model.

The comparison is intentionally not framed as “the agent knows the hidden
state.” The evaluator may inspect the final state, but the model never sees
that inspection.

## Code

`evals/live_qwen_goal_selection_ablation.py` runs:

1. two conditions: `self_goal` and `random_goal`;
2. two worlds: mailbox manipulation and numeric balancing;
3. two fixed seeds per world;
4. one shared Qwen action model and ten steps per episode;
5. aggregate-only JSON output, with raw responses and API keys excluded.

The self-goal path calls the existing proposal-only goal selector. The random
path uses seeded selection, so the control is reproducible without granting
the evaluator hidden information during action selection.

## Verification

Local verification passed:

```text
python -m py_compile evals/live_qwen_goal_selection_ablation.py
python -m py_compile evals/live_qwen_goal_contract_recovery.py
all tests/test_*.py
```

The bounded live run used `stack:qwen3-5-397b-1` through the Adaption API.
It completed 8 episodes:

| Condition | Successes | Episodes | API calls |
| --- | ---: | ---: | ---: |
| Qwen self-goal | 4 | 4 | 22 |
| Seeded random goal | 3 | 4 | 19 |

The artifact records `raw_responses_saved: false` and
`api_key_printed: false`. The result is reproducible as a smoke ablation, but
the sample is too small to support a confidence interval or a Gate C claim.

### Structured contract and disturbance follow-up

The follow-up evaluator requires Qwen to commit to both a public target and an
observable criterion before acting. It then injects one evaluator-only
disturbance after the second action when the episode reaches that point. The
control uses a seeded-random target with the corresponding valid criterion.

The live Qwen run produced valid contracts in 4/4 episodes for both
conditions. Among episodes where the disturbance was actually injected,
self-contract recovered in 1/3 and seeded-random recovered in 4/4. One
self-contract episode stopped before the disturbance and is not counted as a
recovery success. This is a negative/insufficient result for autonomous
recovery, not evidence of AGI.

The separate evaluator is
`evals/live_qwen_goal_contract_recovery.py`, and its aggregate artifact is
`artifacts/live_qwen_goal_contract_recovery.json`.

Manual QA:

1. Run the evaluator with a permitted Adaption API key and a fresh output
   path.
2. Confirm the model identifier is the Qwen identifier above.
3. Confirm both conditions use the same seeds, worlds, action set, and step
   budget.
4. Confirm the output contains only episode metadata and aggregate-safe
   fields.
5. Repeat with at least five preregistered seeds and add novelty-only and
   fresh-copy controls before interpreting the result.

## Five-seed Qwen ablation

The public-candidate self-goal comparison was repeated on five seeds
(`127, 139, 151, 163, 173`) across the same mailbox and balance worlds. The
evaluator now distinguishes provider unavailability from an invalid structured
model response.

| Condition | World | Successes | Completed | Invalid response | Success rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Self-goal | Mailbox | 4 | 4 | 1 | 1.00 |
| Self-goal | Balance | 5 | 5 | 0 | 1.00 |
| Random-goal | Mailbox | 5 | 5 | 0 | 1.00 |
| Random-goal | Balance | 3 | 5 | 0 | 0.60 |

There were 97 Qwen API calls. Self-goal completed 9/10 episodes and succeeded
in all 9; one mailbox episode produced an invalid model response. Random-goal
completed 10/10 and succeeded in 8. The difference is suggestive only: the
worlds and goal candidates are researcher-authored, the sample is small, and
the self-goal advantage is confounded by one invalid episode. This does not
establish open-ended goal invention or AGI.

The evaluator is `evals/live_qwen_goal_selection_ablation.py`; the aggregate
artifact is `artifacts/live_qwen_goal_selection_ablation_5seeds_classified.json`.

## Alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| Public-candidate ablation (this change) | Cheap, bounded, isolates goal selection, easy to reproduce | Does not test goal invention; small candidate list can encode the task |
| Open-ended natural-language goal generation | Tests a broader capability and can expose novel targets | Requires a separate falsifiable-criterion parser and a fair evaluator; much easier to confuse verbosity with autonomy |

## Suggested people to talk to

The most useful reviewers are the owner of the withheld-world definitions and
the owner of the model/runtime boundary. The first can check that the
candidate goals do not leak hidden state; the second can check that goal
selection cannot bypass the action and effect boundaries.

## Quiz

<details>
<summary>1. What differs between the two conditions?</summary>

The goal selector differs. The Qwen action policy, worlds, seeds, action
sets, and ten-step limit are held fixed.
</details>

<details>
<summary>2. Why is hidden state allowed in the evaluator?</summary>

It is used only after an episode to score success. It is never provided to
the model during goal selection or action execution.
</details>

<details>
<summary>3. What did the live run show?</summary>

Self-goal succeeded on 4/4 episodes and seeded-random on 3/4. This is initial
evidence, not a statistically supported Gate C result.
</details>

<details>
<summary>4. Why does this not demonstrate open-ended autonomy?</summary>

The model chooses from a researcher-authored public list. It does not invent
a new goal or commit to an independently parsed success criterion.
</details>

<details>
<summary>5. What is the next methodological requirement?</summary>

Use a precommitted falsifiable goal contract and compare against random,
novelty-only, and fresh-copy baselines with matched budgets and more seeds.
</details>

<details>
<summary>6. What did the disturbance follow-up show?</summary>

All contracts were valid, but self-contract recovered 1/3 injected episodes
versus 4/4 for seeded random. The result is negative for a self-selection
advantage and does not pass the long-horizon recovery gate.
</details>