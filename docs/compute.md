# Running without GitHub-hosted Actions minutes

GitHub-hosted minutes for this private repository can run out (2,000 min/month on the current plan). Live experiments
are API-bound, and each one takes 1-3 h of runner time. Options, cheapest to set up first:

1. **Allow paid minutes.** Settings -> Billing and plans -> Budgets and alerts: give Actions a budget above $0.
   Linux runners cost about $0.008/min, so a 3 h live run is about $1.5. No code change is needed. Queued runs start
   once the budget allows.
2. **Self-hosted runner (no minute limit; more CPU for local adapter evaluation).** On a dedicated machine or VPS
   (not one that runs production services: experiments execute model-written code, sandboxed but still untrusted):
   Settings -> Actions -> Runners -> New self-hosted runner, and follow the shown commands (`./config.sh ...`, then
   `./run.sh` or `./svc.sh install`). Then set the repository variable **`RUNNER=self-hosted`** (Settings ->
   Secrets and variables -> Actions -> Variables). Every workflow uses `runs-on: ${{ vars.RUNNER || 'ubuntu-latest' }}`,
   so it switches with no code change. Delete the variable to go back to hosted runners.
   The machine needs Python 3.11 and `git`. Lean and Docker are only needed for the CI Lean step or the Docker sandbox backend.
   **Never attach a self-hosted runner to a public repository**: pull requests from forks could run code on it.
3. **Public repository.** Standard hosted runners are free without limit for public repositories, and secrets stay
   protected. This publishes the research code, so it is the owner's decision.

Minute savers already in place: `ci.yml` skips the one-shot `claude/run-*` branches. Scheduled workflows
(`autodistill-tick` every 3 h, `nightly` daily) also use minutes. Disable them in the Actions tab if needed.
