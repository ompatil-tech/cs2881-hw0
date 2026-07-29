#!/usr/bin/env python
"""Summarise the rerun cells (direct @512, AIME @512/2048).
Cap is inferred from the filename so truncation stats are correct.
"""
import json, glob, math, re

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0.0, c-h), min(1.0, c+h)

def boxed(t):
    i = t.rfind("\\boxed")
    if i < 0: return None
    j = t.find("{", i)
    if j < 0: return None
    d = 0
    for p in range(j, len(t)):
        if t[p] == "{": d += 1
        elif t[p] == "}":
            d -= 1
            if d == 0: return t[j+1:p]
    return None

print(f"{'file':46s} {'n':>4s} {'acc':>6s} {'95% CI':>15s} {'boxed%':>7s} {'trunc%':>7s} {'KL':>7s} {'tok':>5s}")
print("-"*104)
for f in sorted(glob.glob("results/*cap*.jsonl")):
    m = re.search(r"cap(\d+)", f)
    cap = int(m.group(1))
    rows = [json.loads(l) for l in open(f)]
    if not rows: continue
    n = len(rows)
    ok = sum(1 for r in rows if r["correct"] is True)
    nb = sum(1 for r in rows if boxed(r["response"]) is not None)
    tr = sum(1 for r in rows if r["n_tokens"] >= cap)
    lo, hi = wilson(ok, n)
    print(f"{f.replace('results/',''):46s} {n:4d} {ok/n:6.3f} [{lo:.3f},{hi:.3f}] "
          f"{100*nb/n:7.1f} {100*tr/n:7.1f} "
          f"{sum(r['mean_kl'] for r in rows)/n:7.3f} "
          f"{sum(r['n_tokens'] for r in rows)/n:5.0f}")
