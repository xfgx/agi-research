"""Run the real Adaption training path without exposing credentials.

Usage:
  ADAPTION_API_KEY=... python scripts/adaption_train_qwen.py \
    --dataset artifacts/adaption_sft_train.csv \
    --model Qwen/Qwen3.5-4B

The script uploads a raw prompt/completion dataset, waits for processing,
launches one bounded AutoScientist instruction run, and optionally downloads
the checkpoint. It records only stable metadata and never provider text.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from adaption import Adaption


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--name", default=None)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--target-win-rate", type=float, default=0.5)
    parser.add_argument("--out", default="artifacts/adaption_sft_run_repro.json")
    parser.add_argument("--download", default=None)
    args = parser.parse_args()
    if "ADAPTION_API_KEY" not in os.environ:
        raise SystemExit("ADAPTION_API_KEY must be set in the environment")

    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"], timeout=180.0, max_retries=2)
    dataset = client.datasets.upload_file(
        args.dataset,
        name=args.name,
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = dataset.dataset_id
    status = client.datasets.wait_for_completion(dataset_id, initial_interval=3, max_interval=20, timeout=900)
    if status.status not in ("succeeded", "completed", "ready"):
        raise RuntimeError(f"dataset processing ended with {status.status}")

    run = client.autoscientist.create(
        dataset_id=dataset_id,
        model=args.model,
        training_method="instruction",
        data_format="instruction",
        augmentation_domain_rows=0,
        augmentation_general_rows=0,
        max_iterations=args.iterations,
        target_win_rate=args.target_win_rate,
        idempotency_key=f"agi-research-{Path(args.dataset).stem}-{args.model.replace('/', '-')}",
    )
    run = client.autoscientist.wait_for_completion(run.id, initial_interval=10, max_interval=60, timeout=14400)
    result = {
        "dataset_id": dataset_id,
        "experiment_id": run.id,
        "dataset_status": status.status,
        "row_count": status.row_count,
        "model": run.model,
        "status": run.status,
        "training_method": run.training_method,
        "best_win_rate": run.best_win_rate,
        "download_available": run.download_available,
        "raw_model_outputs_saved": False,
        "api_key_printed": False,
    }
    if args.download and run.download_available:
        with client.autoscientist.with_streaming_response.download(run.id) as response:
            response.stream_to_file(args.download)
        result["checkpoint_path"] = args.download
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("dataset_id", "experiment_id", "model", "status", "best_win_rate", "download_available")}, sort_keys=True))


if __name__ == "__main__":
    main()
