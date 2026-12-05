"""
Night distillation (System 2 -> System 1): compress verified, expensive solutions
into the weights of a small model via an Adaption AutoScientist LoRA run, then
check locally whether the student answers instantly what used to need a skill
or long reasoning.

The teacher signal is ORACLE-VERIFIED only: every training answer comes from a
family's ground-truth generator (the same oracle the skill gate uses), never
from unchecked model text. The core model is not touched; the result is a
separate adapter that must pass held-out evaluation before it is used.

    python evals/distill.py build   --out state/distill/train.jsonl
    python evals/distill.py launch  --data state/distill/train.jsonl --model Qwen/Qwen3.5-2B
    python evals/distill.py status  --run <run_id>
    python evals/distill.py download --run <run_id> --dir state/distill/ckpt
    python evals/distill.py eval    --base Qwen/Qwen3.5-2B --adapter state/distill/ckpt --n 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from task_families import sample  # noqa: E402

FAMILIES = ["arithmetic", "letter_count", "reverse_string", "sort_numbers", "to_binary",
            "digit_sum", "count_vowels", "run_length"]
SUFFIX = " Reply with only the final answer."
TRAIN_SEED, TEST_SEED, OOD_SEED = 7000, 1000, 2000


def build(out: str, per_family: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for f in FAMILIES:
            rows = sample(f, per_family * 3 // 4, TRAIN_SEED) + sample(f, per_family // 4, TRAIN_SEED, hard=True)
            for t, a in rows:
                fh.write(json.dumps({"instruction": t + SUFFIX, "response": a}, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} oracle-verified rows to {out}")


def client():
    import adaption
    return adaption.Adaption(timeout=300)


def launch(data: str, model: str, iterations: int) -> None:
    c = client()
    ds = c.datasets.upload_file(data, name="agi-research-distill", processing_mode="raw",
                                column_mapping={"prompt": "instruction", "completion": "response"})
    print("dataset", ds.dataset_id, flush=True)
    c.datasets.wait_for_completion(ds.dataset_id)
    run = c.autoscientist.create(dataset_id=ds.dataset_id, model=model, training_method="instruction",
                                 max_iterations=iterations, idempotency_key=f"agi-distill-{ds.dataset_id}")
    print("run", run.id, run.status, flush=True)


def status(run_id: str) -> None:
    r = client().autoscientist.get(run_id)
    d = r.model_dump()
    print({k: d.get(k) for k in ("status", "iterations_completed", "max_iterations", "best_win_rate",
                                 "download_available", "error", "model", "training_method")})


def download(run_id: str, dest: str) -> None:
    import tarfile
    os.makedirs(dest, exist_ok=True)
    arc = os.path.join(dest, "ckpt.tgz")
    with client().autoscientist.with_streaming_response.download(run_id) as resp:
        resp.stream_to_file(arc)
    with open(arc, "rb") as fh:
        zstd = fh.read(4) == b"\x28\xb5\x2f\xfd"      # AutoScientist archives are zstd-compressed tar
    if zstd:
        import zstandard
        with open(arc, "rb") as fh, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(fh),
                                                 mode="r|") as tf:
            tf.extractall(dest, filter="data")
    else:
        with tarfile.open(arc) as tf:
            tf.extractall(dest, filter="data")
    print("extracted to", dest, os.listdir(dest))


def _text_only_adapter(adapter: str, base: str = "Qwen/Qwen3.5-2B") -> str:
    """AutoScientist trains Qwen3.5 as an image-text model (keys under
    model.language_model.*); the text-only CausalLM names them model.*. Write a
    renamed copy so PEFT attaches every LoRA module (checked by the caller)."""
    import shutil
    from safetensors.torch import load_file, save_file
    dst = adapter.rstrip("/") + "_text"
    os.makedirs(dst, exist_ok=True)
    sd = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    save_file({k.replace("model.language_model.", "model."): v for k, v in sd.items()},
              os.path.join(dst, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    cfg["exclude_modules"] = None
    cfg["base_model_name_or_path"] = base
    json.dump(cfg, open(os.path.join(dst, "adapter_config.json"), "w"))
    for f in os.listdir(adapter):
        if f.startswith(("tokenizer", "special_tokens", "chat_template")):
            shutil.copy(os.path.join(adapter, f), dst)
    return dst


def evaluate(base: str, adapter: str | None, n: int, out: str | None, families=None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter or base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, _text_only_adapter(adapter))
        n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
        print(f"LoRA modules attached: {n_lora}", flush=True)
        assert n_lora > 0, "adapter did not attach"
    model.eval()
    res = {}
    for f in families or FAMILIES:
        for split, seed, hard in (("test", TEST_SEED, False), ("ood", OOD_SEED, True)):
            ok = 0
            for t, a in sample(f, n, seed, hard=hard):
                msgs = [{"role": "user", "content": t + SUFFIX}]
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                              return_dict=True, enable_thinking=False)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=48, do_sample=False)
                text = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                ok += text.split("\n")[0].strip() == a
            res[f"{f}/{split}"] = ok / n
            print(f"{f:<16}{split:<5}{ok / n:.0%}", flush=True)
    if out:
        json.dump(res, open(out, "w"), indent=2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "launch", "status", "download", "eval"])
    ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--run")
    ap.add_argument("--dir"); ap.add_argument("--base"); ap.add_argument("--adapter")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--per-family", type=int, default=250)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out, a.per_family)
    elif a.cmd == "launch":
        launch(a.data, a.model, a.iterations)
    elif a.cmd == "status":
        status(a.run)
    elif a.cmd == "download":
        download(a.run, a.dir)
    else:
        evaluate(a.base, a.adapter, a.n, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
