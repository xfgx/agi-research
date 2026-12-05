"""
Local (CPU) evaluation of a trainable open model on the coding families, optionally with a LoRA adapter.
Used for Plan B: (1) floor check of candidate students before any training; (2) base vs adapter on held-out families.
No API calls: weights come from the Hugging Face hub.

    python evals/local_code_eval.py --model Qwen/Qwen3.5-2B --families docs/results/weight_learning/families.json \
        --family queue_shrink --n 5 --max-new-tokens 3072 --out out/local.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import run_tests                  # noqa: E402
from learner import extract_code                 # noqa: E402
from code_curriculum import CodeCurriculum       # noqa: E402

SYSTEM = "You are an expert Python programmer. Follow the requested output format exactly."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--families", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=30000, help="held-out evaluation seeds (30000+)")
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    if ":" in a.family:                          # built-in template as a family, e.g. hard:stack_vm
        from codetasks import builtin_family_task
        make_task = lambda seed: builtin_family_task(a.family, seed)
    else:
        make_task = next(f for f in CodeCurriculum(model=None, path=a.families).load().families
                         if f.name == a.family).make_task
    tok = AutoTokenizer.from_pretrained(a.adapter or a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    if a.adapter:
        from peft import PeftModel
        from distill import _text_only_adapter
        model = PeftModel.from_pretrained(model, _text_only_adapter(a.adapter, a.model))
        n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
        print(f"LoRA modules attached: {n_lora}", flush=True)
        assert n_lora > 0, "adapter did not attach"
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    rows = []
    for i in range(a.n):
        t = make_task(a.seed + i)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["task"]}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                      enable_thinking=a.thinking)
        enc = enc.to(model.device)
        t0 = time.time()
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
        new = g[0, enc["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        code = extract_code(text.split("</think>")[-1])
        hid = run_tests(code, t["fn"], t["hidden"])
        rows.append({"i": i, "tokens": int(new.shape[0]), "hit_cap": int(new.shape[0]) >= a.max_new_tokens,
                     "has_code": bool(code), "pass": hid["passed"] == hid["total"],
                     "hidden_frac": hid["passed"] / hid["total"], "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    res = {"model": a.model, "adapter": a.adapter, "family": a.family, "thinking": a.thinking,
           "max_new_tokens": a.max_new_tokens, "pass": sum(r["pass"] for r in rows) / len(rows), "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"{a.family} {a.model} thinking={a.thinking}: pass {res['pass']:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
