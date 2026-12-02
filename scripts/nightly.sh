#!/usr/bin/env bash
# One bounded "night shift": verify the core, run one evolution cycle on the
# persistent skill library, advance the distillation state machine. Safe to run
# repeatedly (each step is idempotent or waits). Requires ADAPTION_API_KEY in
# the environment (never in this file).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 src/constitution.py verify
# First run (empty state): start from the committed seed (champions by run id,
# autodistill bookkeeping, merged training set), not from scratch.
if [ ! -f state/adapters/registry.json ] && [ -d state_seed ]; then
  mkdir -p state && cp -r state_seed/. state/
  echo "state initialised from state_seed/"
fi
STAMP=$(date +%Y%m%d-%H%M)
SEED=$(( $(date +%s) / 86400 ))        # one fresh trace seed per day
python3 src/pipeline.py --model adaption --state state/cycle \
  --families-file docs/results/cur2/families.json --n-probe 6 --forks 3 --distill --distill-seed "$SEED" \
  --workers 12 --min-score 0.15 --max-calls "${MAX_CALLS:-3000}"
mkdir -p state/reports && cp state/cycle/cycle_report.json "state/reports/cycle-$STAMP.json"
python3 src/autodistill.py tick --role answerer --traces 'state/cycle/distill_train*.jsonl'
python3 src/autodistill.py status --role answerer
