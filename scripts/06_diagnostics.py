#!/usr/bin/env python
"""Honest parse and truncation diagnostics, recomputed from stored responses.

The main script's parse_ok flag falls back to 'last number anywhere in the
text', so it reports success even on truncated responses that never produced
an answer. This recomputes the real numbers.
"""
import json, glob, os

BAND = os.environ.get("BAND", "L24-31")
CAP = {"direct": 48, "cot": 512}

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

print(f"\nBAND {BAND}")
print(f"{'dataset':8s} {'prompt':6s} {'abl':7s} {'n':>4s} {'acc':>6s} "
      f"{'boxed%':>7s} {'trunc%':>7s} {'acc|done':>9s}")
print("-"*64)
for f in sorted(glob.glob(f"results/*_{BAND}.jsonl")):
    if "cap" in os.path.basename(f): continue   # cap reruns handled by 07
    if "_k" in os.path.basename(f): continue    # k-sweep cells handled by 13
    rows = [json.loads(l) for l in open(f)]
    if not rows: continue
    r0 = rows[0]; cap = CAP[r0["prompt"]]; n = len(rows)
    nb   = sum(1 for r in rows if boxed(r["response"]) is not None)
    trn  = sum(1 for r in rows if r["n_tokens"] >= cap)
    done = [r for r in rows if r["n_tokens"] < cap]
    acc  = sum(1 for r in rows if r["correct"]) / n
    accd = (sum(1 for r in done if r["correct"]) / len(done)) if done else float("nan")
    print(f"{r0['dataset']:8s} {r0['prompt']:6s} {r0['ablation']:7s} {n:4d} "
          f"{acc:6.3f} {100*nb/n:7.1f} {100*trn/n:7.1f} {accd:9.3f}")

print("\nboxed%   = responses with a real \\boxed{} answer")
print("trunc%   = responses that hit the token cap and never finished")
print("acc|done = accuracy among responses that actually finished")
print("\nNote: stored responses are the last 1500 chars only. Fine for finding")
print("a trailing \\boxed{}, but the start of long CoT traces is not retained.")
