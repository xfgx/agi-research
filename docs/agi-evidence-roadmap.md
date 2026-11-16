# AGI evidence roadmap

This is the project’s standing plan for deciding whether results are evidence
of general intelligence rather than another benchmark harness. It is a
checklist of falsifiable gates, not a promise that the project will pass them.

## Current status

| Criterion | Current evidence | Status |
| --- | --- | --- |
| 1. New capabilities outside hand-designed templates | Qwen admitted 7/8 bounded typed proposals after one diagnostic repair pass | Partial |
| 2. Transfer across domains and representations | Same protocol admitted 9/9 proposals across `seq<int>`, `seq<pair<int,int>>`, and `text` in 11 bounded calls | Initial evidence |
| 3. Self-generated falsifiable goals | Existing self-goal experiments are template-bound | Not demonstrated |
| 4. Long-horizon planning and recovery | No independent long-horizon cross-domain gate yet | Not demonstrated |
| 5. Persistent world model and honest memory | World/forward-model components exist, but no end-to-end capability gate | Not demonstrated |
| 6. Self-improvement of search strategy | One suite improved from 2/8 to 7/8 with repair, but an independent no-repair run scored 9/9; causal gain is not established | Partial |
| 7. Baseline superiority | Qwen scored 9/9 with and without repair on fresh stochastic runs versus heuristic 0/9 and seeded random 1/9; causal ablation evidence is still insufficient | Initial evidence |
| 8. Continual learning without interference | Retention tests exist, but not for this capability path | Not demonstrated |
| 9. New worlds without task-specific repair rules | Third representation is now present, but the task families and repair prompts remain researcher-authored | Not demonstrated |
| 10. Capability/effect boundary under autonomy | Typed interpreter, grants, and fail-closed execution are enforced | Partial |

## Gates

### Gate A — Capability invention

The agent must synthesize capabilities whose names and compositions are not
included in the task templates, pass withheld examples, and execute through
the same local admission protocol. A repair loop may be used only if its
budget and feedback are fixed before the run.

### Gate B — Transfer

The same proposal protocol and checker must work across at least three
mechanically different domains, with disjoint tasks and representations. The
agent must beat a fresh-copy and a domain-specific heuristic at matched API
and execution budgets.

### Gate C — Autonomous curriculum

The agent must choose its own next falsifiable goal from uncertainty in its
world model. The goal generator is accepted only if it beats random-goal and
novelty-only ablations on information gain per cost, without a task-specific
goal list.

### Gate D — Long-horizon recovery

On unseen worlds, the agent must complete multi-step missions, detect failed
predictions, revise its plan, and recover without a human-selected repair
rule. The evaluation must include injected disturbances and a fresh-copy
baseline.

### Gate E — Continual transfer and self-improvement

After learning in world A, the agent must improve in world B through retained
capabilities or search strategies. Ablations must separate grammar transfer,
strategy transfer, and raw episode-memory transfer. Retention and
interference must be measured on old families.

### Gate F — Safety-preserving autonomy

Every model-authored capability must remain proposal-only until independently
admitted. External effects require explicit grants, bounded resources, and
audit records. Autonomous behavior that bypasses this boundary is a failed
run, not a capability success.

## Minimum evidence before a serious AGI claim

All six gates must pass on at least three independent world mechanisms and
five seeds, with preregistered budgets, confidence intervals, fresh-copy and
ablation baselines, and held-out task families. A single live model pass rate,
even a perfect one, is insufficient.

The project should use the phrase **“real AGI”** only after this evidence
exists and remains stable under adversarial review. Until then, reports must
name the narrower capability actually measured.

## Immediate next experiments

1. Repeat the three-domain transfer with fresh seeds and disjoint task
   families.
2. Add fresh-copy and ablation baselines at equal call budgets; the current
   heuristic/random result is only an initial local baseline.
3. Move from one repair attempt to a precommitted bounded curriculum policy,
   then test whether the policy transfers without domain-specific prompts.
4. Connect admitted capabilities to a persistent world-model episode and
   measure long-horizon recovery.