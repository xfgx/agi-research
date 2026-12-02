"""Independent audit of gold labels from model-proposed families (hand-written reference solvers).

    python evals/audit_labels.py state/<run>/families.json
"""
import json, re, sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from task_families import register_family, sample
fams = json.load(open(sys.argv[1]))
for f in fams: register_family(f["name"], f["code"])
def lcs(a, b):
    p = [0]*(len(b)+1)
    for x in a:
        c = [0]
        for j, y in enumerate(b):
            c.append(p[j]+1 if x == y else max(p[j+1], c[-1]))
        p = c
    return p[-1]
def ref(name, t):
    if name == "longest_common_subsequence":
        a, b = re.findall(r"'([ab]*)'", t); return str(lcs(a, b))
    if name == "count_inversions":
        xs = list(map(int, t.split("List:")[1].split(","))); return str(sum(xs[i] > xs[j] for i in range(len(xs)) for j in range(i+1, len(xs))))
    if name == "minimum_coin_change":
        coins = list(map(int, re.search(r"denominations: ([\d, ]+),", t).group(1).split(",")))
        tgt = int(re.search(r"make exactly (\d+)", t).group(1))
        best = [0] + [10**9]*tgt
        for v in range(1, tgt+1):
            best[v] = min(best[v-c] + 1 for c in coins if c <= v)
        return str(best[tgt])
def ref2(name, t):
    if name == "count_palindromic_substrings":
        s = re.search(r"string '([a-z]*)'", t).group(1)
        return str(sum(s[i:j] == s[i:j][::-1] for i in range(len(s)) for j in range(i+1, len(s)+1)))
    if name == "count_distinct_permutations":
        import itertools, math, collections
        s = re.search(r"letters of '([a-z]*)'", t).group(1)
        if len(s) <= 8:
            return str(len(set(itertools.permutations(s))))
        r = math.factorial(len(s))
        for c in collections.Counter(s).values(): r //= math.factorial(c)
        return str(r)
    if name == "count_primes_in_range":
        lo, hi = map(int, re.search(r"\[(\d+), (\d+)\]", t).groups())
        return str(sum(all(k % d for d in range(2, int(k**0.5)+1)) for k in range(max(lo, 2), hi+1)))
    return ref(name, t)
for f in fams:
    n = f["name"]; bad = tot = 0
    for hard in (False, True):
        for t, a in sample(n, 150, 777, hard):
            tot += 1; bad += ref2(n, t) != a
    print(n, "label errors:", bad, "/", tot)
