"""
Analyse a Plan B evaluation directory (wl_base_<family>.json / wl_adapter_<family>.json from local_code_eval.py):
per-family base vs adapter, and paired bootstrap CIs over HELD-OUT tasks (pre-registered rule: transfer only if the
CI of the hidden-test fraction or of the pass rate is above 0).

    python evals/wl_analyze.py --dir docs/results/weight_learning/eval3 --heldout elementary_ca,instant_runoff,...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from stats import paired_bootstrap   # noqa: E402


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "wl_*.json")):
        r = json.load(open(f))
        arm = "adapter" if r.get("adapter") else "base"
        out[(arm, r["family"])] = {row["i"]: row for row in r["rows"]}
    return out


def analyse(d, heldout):
    data = load(d)
    fams = sorted({f for _, f in data})
    res = {"per_family": {}, "missing": []}
    pooled = {"held": {"base": [], "adapter": [], "bf": [], "af": []},
              "train": {"base": [], "adapter": [], "bf": [], "af": []}}
    for f in fams:
        b, a = data.get(("base", f)), data.get(("adapter", f))
        if not b or not a:
            res["missing"].append(f)
            continue
        ids = sorted(set(b) & set(a))
        g = pooled["held" if f in heldout else "train"]
        for i in ids:
            g["base"].append(float(b[i]["pass"])); g["adapter"].append(float(a[i]["pass"]))
            g["bf"].append(b[i]["hidden_frac"]); g["af"].append(a[i]["hidden_frac"])
        res["per_family"][f] = {"split": "heldout" if f in heldout else "train", "n": len(ids),
                                "base_pass": sum(b[i]["pass"] for i in ids), "adapter_pass": sum(a[i]["pass"] for i in ids),
                                "base_frac": round(sum(b[i]["hidden_frac"] for i in ids) / len(ids), 3),
                                "adapter_frac": round(sum(a[i]["hidden_frac"] for i in ids) / len(ids), 3),
                                "base_has_code": sum(b[i]["has_code"] for i in ids),
                                "adapter_has_code": sum(a[i]["has_code"] for i in ids)}
    for k, g in pooled.items():
        if g["base"]:
            res[k] = {"n": len(g["base"]), "pass": paired_bootstrap(g["base"], g["adapter"]),
                      "hidden_frac": paired_bootstrap(g["bf"], g["af"]),
                      "base_pass_rate": sum(g["base"]) / len(g["base"]),
                      "adapter_pass_rate": sum(g["adapter"]) / len(g["adapter"])}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--heldout", required=True)
    a = ap.parse_args()
    res = analyse(a.dir, set(a.heldout.split(",")))
    print(json.dumps(res, indent=2, default=str))
    json.dump(res, open(os.path.join(a.dir, "analysis.json"), "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
