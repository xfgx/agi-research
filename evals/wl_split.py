"""
Plan B held-out split v2 (eval4): every hand-written template plus the generated families that have no look-alike in
the 7 TRAIN families. Look-alike = word-set Jaccard of the specs >= 0.30 to any train family, or the structural pattern
"repeatedly rewrite/delete at the smallest qualifying index" (remove_dominant). Writes the split with the overlaps.

    python evals/wl_split.py --out docs/results/weight_learning/split_v2.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import codetasks as ct   # noqa: E402

FAMILIES = os.path.join(os.path.dirname(__file__), "..", "docs/results/weight_learning/families.json")
TRAIN = ["chip_fire", "parity_merge", "prune_cyclic_peaks", "reduce_coprime", "reduce_until_one", "remove_triplets",
         "survive_prefix"]
STRUCTURAL_LOOKALIKES = ["remove_dominant"]
THRESHOLD = 0.30


def jaccard(a: str, b: str) -> float:
    a, b = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return len(a & b) / len(a | b)


def specs() -> dict:
    out = {f["name"]: f["spec"] for f in json.load(open(FAMILIES, encoding="utf-8"))}
    for kind, pool in (("builtin", ct.TEMPLATES), ("hard", ct.HARD_TEMPLATES)):
        for t in pool:
            out[f"{kind}:{t.__name__}"] = t(random.Random(0))[1]
    return out


def split() -> dict:
    s = specs()
    rows = {}
    for name, spec in s.items():
        if name in TRAIN:
            continue
        ov, nearest = max((round(jaccard(spec, s[t]), 3), t) for t in TRAIN)
        rows[name] = {"max_overlap": ov, "nearest_train": nearest,
                      "excluded": ov >= THRESHOLD or name in STRUCTURAL_LOOKALIKES}
    return {"train": TRAIN, "threshold": THRESHOLD, "heldout": sorted(n for n, r in rows.items() if not r["excluded"]),
            "excluded": sorted(n for n, r in rows.items() if r["excluded"]), "overlap": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    res = split()
    json.dump(res, open(ap.parse_args().out, "w"), indent=2)
    print(f"held-out {len(res['heldout'])}: {', '.join(res['heldout'])}\nexcluded: {res['excluded']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
