"""
Stage 8: distil the orchestrator's expensive step — routing a free-form request
to a verified skill — from the big model into a small local LoRA "router".

Teacher trajectories are kept only if VERIFIED end to end: the big model's
rewrite passed the data-preservation check, the named skill fired on it, and
the skill's answer equals the oracle's gold. At inference the student's output
goes through the same checks, so a bad student can cause fallbacks but not
wrong answers.

    python evals/distill_router.py build  --out state/drouter/train.jsonl --per-family 140 --workers 16
    python evals/distill.py launch --data state/drouter/train.jsonl --model Qwen/Qwen3.5-2B
    python evals/distill_router.py eval --adapter state/drouter/ckpt --n 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from program_skills import ProgramSkill, ProgramSkillLibrary   # noqa: E402
from router import Router, data_tokens                         # noqa: E402
from task_families import register_family, sample              # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "cur2")
PARA = ("Rewrite the following task in different, natural wording, as a real user might ask it. "
        "Keep every number and every quoted string exactly as is (keep the quotes), and keep the "
        "requested answer format. Reply with only the rewritten task.")


def load_lib():
    for f in json.load(open(os.path.join(RES, "families.json"), encoding="utf-8")):
        register_family(f["name"], f["code"])
    return ProgramSkillLibrary(skills=[ProgramSkill(**s) for s in json.load(
        open(os.path.join(RES, "skills.json"), encoding="utf-8"))["skills"]])


def sft_prompt(router: Router, request: str) -> str:
    """Flatten router instructions + formats + request into one SFT prompt."""
    return router.instructions + "\n\n" + router.prompt(request)[0]["content"]


def paraphrases(model, lib, seed, per_family, workers):
    items = []
    for s in sorted(lib.skills, key=lambda s: s.family):
        items += [(t, g) for hard in (False, True) for t, g in sample(s.family, per_family // 2, seed, hard=hard)]
    with ThreadPoolExecutor(workers) as ex:
        paras = list(ex.map(lambda x: (model.generate(PARA, [{"role": "user", "content": x[0]}]) or "").strip(), items))
    return [(p, g) for (t, g), p in zip(items, paras) if p and p != t and data_tokens(p) == data_tokens(t)]


def build(out, per_family, workers):
    from model_port import AdaptionModel
    lib, model = load_lib(), AdaptionModel()
    kept = paraphrases(model, lib, 7000, per_family, workers)
    router = Router(model=model, library=lib)
    answers = router.solve_batch([p for p, _ in kept], workers=workers)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for (p, g), a, ev in zip(kept, answers, router.events):
            if a is not None and a.strip() == g:          # verified trajectory only
                fh.write(json.dumps({"instruction": sft_prompt(router, p),
                                     "response": f"FAMILY: {ev['family']}\nTASK: {ev['canonical']}"},
                                    ensure_ascii=False) + "\n")
                n += 1
    print(f"paraphrases kept {len(kept)}; verified router trajectories written: {n} -> {out}")


class LocalModel:
    """ModelPort over a local HF model (+ optional LoRA): the System-1 router."""
    def __init__(self, base="Qwen/Qwen3.5-2B", adapter=None, max_new_tokens=220):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from distill import _text_only_adapter
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base)
        self.m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
        if adapter:
            from peft import PeftModel
            self.m = PeftModel.from_pretrained(self.m, _text_only_adapter(adapter))
        self.m.eval()
        self.max_new_tokens = max_new_tokens
        self.calls = 0

    def generate(self, instructions, messages):
        self.calls += 1
        content = instructions + "\n\n" + messages[-1]["content"]
        enc = self.tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True, enable_thinking=False)
        with self.torch.no_grad():
            g = self.m.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(adapter, n, workers, out, arms=("big_model", "base_2b", "lora_2b"), stride=1):
    """Same fresh paraphrases (seed 3000) routed by: big model, base 2B, LoRA 2B."""
    from model_port import AdaptionModel
    import time
    lib = load_lib()
    cache = os.path.join(os.path.dirname(out), "eval_paraphrases.json")
    if os.path.exists(cache):
        kept = [tuple(x) for x in json.load(open(cache))]
    else:
        kept = paraphrases(AdaptionModel(), lib, 3000, n * 2, workers)
        json.dump(kept, open(cache, "w"), ensure_ascii=False)
    kept = kept[::stride]   # every k-th item keeps the per-family mix (CPU budget for local arms)
    print(f"eval paraphrases: {len(kept)} (stride {stride})", flush=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    for name, mk in (("big_model", lambda: AdaptionModel()),
                     ("base_2b", lambda: LocalModel()),
                     ("lora_2b", lambda: LocalModel(adapter=adapter))):
        if name not in arms:
            continue
        model = mk()
        r = Router(model=model, library=lib)
        t0 = time.time()
        ans = r.solve_batch([p for p, _ in kept], workers=workers if name == "big_model" else 1)
        dt = (time.time() - t0) / len(kept)
        right = sum(1 for a, (_, g) in zip(ans, kept) if a is not None and a.strip() == g)
        wrong = sum(1 for a, (_, g) in zip(ans, kept) if a is not None and a.strip() != g)
        reasons = {}
        for e in r.events:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        res[name] = {"routed_right": right, "wrong": wrong, "n": len(kept), "secs_per_request": round(dt, 2),
                     "reasons": reasons}
        res[name]["failed_requests"] = [p for (p, _), a in zip(kept, ans) if a is None]
        print(name, {k: v for k, v in res[name].items() if k != "failed_requests"}, flush=True)
        json.dump(res, open(out, "w"), indent=2)
        del model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--out", default="state/drouter/train.jsonl")
    ap.add_argument("--per-family", type=int, default=140)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--arms", default="big_model,base_2b,lora_2b")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out, a.per_family, a.workers)
    else:
        evaluate(a.adapter, a.n, a.workers, a.out, tuple(a.arms.split(",")), a.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
