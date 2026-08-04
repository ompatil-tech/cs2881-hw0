#!/usr/bin/env python
"""Detect degenerate repetition loops in stored response tails.
A response is 'degenerate' if some 1-3 word n-gram covers >50% of the last
400 characters. Note: responses are stored as the last 1500 chars only.
"""
import json, glob, os, re
from collections import Counter

def degenerate(text, window=400, thresh=0.5):
    t = text[-window:]
    w = t.split()
    if len(w) < 8: return False
    for n in (1, 2, 3):
        grams = [" ".join(w[i:i+n]) for i in range(len(w)-n+1)]
        if not grams: continue
        top, cnt = Counter(grams).most_common(1)[0]
        if not top.strip(): continue
        if cnt * len(top) / max(1, len(t)) > thresh: return True
    return False

CELLS = [
 ("GSM8K CoT clean      L29-34", "results/gsm8k_cot_clean_L29-34.jsonl", 512),
 ("GSM8K CoT J-space    L29-34", "results/gsm8k_cot_jspace_L29-34.jsonl", 512),
 ("GSM8K CoT random     L29-34", "results/gsm8k_cot_random_L29-34.jsonl", 512),
 ("GSM8K CoT J-space k50 L24-31","results/gsm8k_cot_jspace_k50_L24-31.jsonl", 512),
 ("GSM8K CoT J-space k10 L24-31","results/gsm8k_cot_jspace_L24-31.jsonl", 512),
 ("MATH500 CoT clean    L29-34", "results/math500_cot_clean_L29-34.jsonl", 512),
 ("MATH500 CoT J-space  L29-34", "results/math500_cot_jspace_L29-34.jsonl", 512),
 ("MATH500 CoT random   L29-34", "results/math500_cot_random_L29-34.jsonl", 512),
]
print(f"{'cell':30s} {'n':>4s} {'trunc':>6s} {'degen':>6s} {'degen|trunc':>12s}")
print("-"*64)
for lab, path, cap in CELLS:
    if not os.path.exists(path):
        print(f"{lab:30s} MISSING"); continue
    rows=[json.loads(l) for l in open(path)]
    n=len(rows)
    tr=[r for r in rows if r["n_tokens"]>=cap]
    dg=[r for r in rows if degenerate(r["response"])]
    dgt=[r for r in tr if degenerate(r["response"])]
    print(f"{lab:30s} {n:4d} {len(tr):6d} {len(dg):6d} "
          f"{len(dgt):5d}/{len(tr):<6d}")
