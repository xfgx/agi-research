#!/usr/bin/env python3
"""Phase 1 forward-model versus persistence and shuffled-history baselines."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import run_phase1_evaluation


if __name__ == "__main__":
    print(json.dumps(run_phase1_evaluation(), indent=2, sort_keys=True))