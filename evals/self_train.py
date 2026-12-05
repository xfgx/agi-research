"""
Plan B, step 2: rejection-sampling self-training with REASONING TRACES (STaR-style), and fast evaluation with vLLM.

  gen    the student (thinking on, sampling) solves TRAIN-family tasks; replies that pass all oracle tests become SFT
         rows {prompt, reasoning, completion}. Nothing from held-out families is generated (asserted).
  merge  base + LoRA adapter -> merged full weights (so vLLM can serve the trained student without LoRA support).
  eval   greedy evaluation in the local_code_eval.py output format (wl_<arm>_<family>.json), so wl_analyze.py applies.

No Adaption API calls here. Runs on a GPU box with vllm installed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from codetasks import builtin_family_task, run_tests   # noqa: E402
from learner import extract_code                       # noqa: E402
from code_curriculum import CodeCurriculum             # noqa: E402
from wl_split import TRAIN, split                      # noqa: E402

SYSTEM = "You are an expert Python programmer. Follow the requested output format exactly."
FAMILIES = os.path.join(os.path.dirname(__file__), "..", "docs/results/weight_learning/families.json")


def task_maker(family):
    if ":" in family:
        return lambda seed: builtin_family_task(family, seed)
    return next(f for f in CodeCurriculum(model=None, path=FAMILIES).load().families if f.name == family).make_task


def split_reply(text):
    """(reasoning, answer) from a Qwen thinking reply; reasoning is '' if the reply has no closed think block."""
    if "</think>" not in text:
        return "", text
    head, answer = text.split("</think>", 1)
    return head.replace("<think>", "").strip(), answer.strip()


def llm(model, max_len):
    from vllm import LLM
    # text only: no image/video encoder budget; Qwen3.5's linear-attention state caps concurrent sequences
    return LLM(model=model, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=0.9, seed=0,
               max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0})


def chat(engine, prompts, params, thinking):
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
    outs = engine.chat(msgs, params, chat_template_kwargs={"enable_thinking": thinking}, use_tqdm=False)
    return [[(c.text, len(c.token_ids), c.finish_reason) for c in o.outputs] for o in outs]


def gen(a):
    from vllm import SamplingParams
    fams = a.families.split(",")
    held = set(split()["heldout"])
    assert not set(fams) & held and set(fams) <= set(TRAIN), "gen only on TRAIN families"
    engine = llm(a.model, a.max_tokens + 2048)
    params = SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=a.seed)
    os.makedirs(a.out, exist_ok=True)
    sft, stats = [], {}
    for fam in fams:
        mk = task_maker(fam)
        tasks = [mk(a.seed + i) for i in range(a.n_tasks)]
        t0 = time.time()
        res = chat(engine, [t["task"] for t in tasks], params, thinking=True)
        s = {"tasks": len(tasks), "samples": 0, "passed": 0, "closed_think": 0, "tasks_solved": 0, "rows": 0,
             "tokens": 0, "seconds": 0.0}
        for t, outs in zip(tasks, res):
            kept = set()
            for text, ntok, fin in outs:
                reasoning, answer = split_reply(text)
                code = extract_code(answer)
                r = run_tests(code, t["fn"], t["public"] + t["hidden"])
                ok = bool(reasoning) and r["passed"] == r["total"]
                s["samples"] += 1; s["tokens"] += ntok; s["closed_think"] += bool(reasoning); s["passed"] += ok
                if ok and code not in kept and len(kept) < a.per_task:
                    kept.add(code)
                    sft.append({"prompt": t["task"], "reasoning": reasoning, "completion": answer, "family": fam})
            s["tasks_solved"] += bool(kept); s["rows"] += len(kept)
        s["seconds"] = round(time.time() - t0, 1)
        stats[fam] = s
        print(fam, json.dumps(s), flush=True)
    with open(os.path.join(a.out, "sft_reasoning.jsonl"), "w", encoding="utf-8") as fh:
        for r in sft:
            assert r["family"] in TRAIN
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"stats": stats, "rows": len(sft), "args": vars(a)}, open(os.path.join(a.out, "gen_stats.json"), "w"),
              indent=2)
    print(f"rows {len(sft)}")
    return 0


def merge(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from distill import _text_only_adapter
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, _text_only_adapter(a.adapter, a.model))
    n = sum(1 for k, _ in model.named_modules() if k.endswith("lora_A"))
    assert n > 0, "adapter did not attach"
    model.merge_and_unload().save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    print(f"merged {n} LoRA modules into {a.out}")
    return 0


def evaluate(a):
    from vllm import SamplingParams
    engine = llm(a.model, a.max_tokens + 2048)
    params = SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens)
    os.makedirs(a.out, exist_ok=True)
    for fam in a.families.split(","):
        mk = task_maker(fam)
        tasks = [mk(a.seed + i) for i in range(a.n)]
        t0 = time.time()
        res = chat(engine, [t["task"] for t in tasks], params, thinking=a.thinking)
        per = (time.time() - t0) / len(tasks)
        rows = []
        for i, (t, outs) in enumerate(zip(tasks, res)):
            text, ntok, fin = outs[0]
            code = extract_code(split_reply(text)[1] if a.thinking else text)
            hid = run_tests(code, t["fn"], t["hidden"])
            rows.append({"i": i, "tokens": ntok, "hit_cap": fin == "length", "has_code": bool(code),
                         "pass": hid["passed"] == hid["total"], "hidden_frac": hid["passed"] / hid["total"],
                         "seconds": round(per, 1)})
        out = {"model": a.model, "adapter": a.arm == "adapter" or None, "family": fam, "thinking": a.thinking,
               "max_new_tokens": a.max_tokens, "pass": sum(r["pass"] for r in rows) / len(rows), "rows": rows}
        json.dump(out, open(os.path.join(a.out, f"wl_{a.arm}_{fam.replace(':', '__')}.json"), "w"), indent=2)
        print(f"{fam} {a.arm}: pass {out['pass']:.0%} cap {sum(r['hit_cap'] for r in rows)}/{len(rows)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", default="Qwen/Qwen3.5-4B")
    g.add_argument("--families", default=",".join(TRAIN))
    g.add_argument("--n-tasks", type=int, default=100)
    g.add_argument("--k", type=int, default=4)
    g.add_argument("--per-task", type=int, default=2)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--max-tokens", type=int, default=6144)
    g.add_argument("--seed", type=int, default=20000)
    g.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--model", default="Qwen/Qwen3.5-4B")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--arm", choices=["base", "adapter"], required=True)
    e.add_argument("--families", required=True)
    e.add_argument("--n", type=int, default=8)
    e.add_argument("--seed", type=int, default=40000)
    e.add_argument("--thinking", action="store_true")
    e.add_argument("--max-tokens", type=int, default=6144)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"gen": gen, "merge": merge, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
