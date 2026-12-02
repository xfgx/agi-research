#!/usr/bin/env bash
# One bounded "night shift": verify the core, run one evolution cycle, advance
# the distillation state machine. Safe to run repeatedly (each step is idempotent
# or waits). Requires ADAPTION_API_KEY in the environment (never in this file).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 src/constitution.py verify
STAMP=$(date +%Y%m%d-%H%M)
python3 src/pipeline.py --model adaption --state "state/cycles/$STAMP" \
  --families-file docs/results/cur2/families.json --n-probe 6 --forks 3 --distill \
  --workers 12 --min-score 0.15 --max-calls "${MAX_CALLS:-3000}"
python3 src/autodistill.py tick --role answerer --traces 'state/cycles/*/distill_train*.jsonl' 'state/cycle_live/distill_train*.jsonl'
python3 src/autodistill.py status --role answerer
