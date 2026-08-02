#!/usr/bin/env python
"""Protection at both bands, with exposure and answer-production separated."""
import json, os

CAP = 512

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

def stats(path):
    if not os.path.exists(path): return None
    rows = [json.loads(l) for l in open(path)]
    if not rows: return None
    n = len(rows)
    ans = [r for r in rows if boxed(r["response"]) is not None]
    return {"n": n,
            "acc": sum(1 for r in rows if r["correct"] is True)/n,
            "tok": sum(r["n_tokens"] for r in rows)/n,
            "boxed": len(ans)/n,
            "trunc": sum(1 for r in rows if r["n_tokens"] >= CAP)/n,
            "acc_given_answer": (sum(1 for r in ans if r["correct"] is True)/len(ans))
                                if ans else float("nan")}

def path_for(ds, pr, abl, band):
    return (f"results/{ds}_direct_{abl}_cap512_{band}.jsonl" if pr == "direct"
            else f"results/{ds}_cot_{abl}_{band}.jsonl")

for band in ("L24-31", "L29-34"):
    print(f"\n{'='*84}\nBAND {band}\n{'='*84}")
    print(f"{'ds':9s} {'prompt':6s} {'abl':7s} {'acc':>6s} {'tok':>5s} "
          f"{'boxed%':>7s} {'trunc%':>7s} {'acc|ans':>8s} {'drop':>6s} {'drop/100tok':>11s}")
    print("-"*84)
    for ds in ("gsm8k", "math500"):
        prot = {}
        for pr in ("direct", "cot"):
            base = stats(path_for(ds, pr, "clean", band))
            if base is None:
                print(f"{ds:9s} {pr:6s} MISSING"); continue
            for abl in ("clean", "jspace", "random"):
                s = stats(path_for(ds, pr, abl, band))
                if s is None: continue
                drop = base["acc"] - s["acc"]
                per100 = 100*drop/s["tok"] if s["tok"] else float("nan")
                if abl == "jspace": prot[pr] = (drop, per100)
                print(f"{ds:9s} {pr:6s} {abl:7s} {s['acc']:6.3f} {s['tok']:5.0f} "
                      f"{100*s['boxed']:7.1f} {100*s['trunc']:7.1f} "
                      f"{s['acc_given_answer']:8.3f} "
                      f"{drop:6.3f} {per100:11.3f}")
        if "direct" in prot and "cot" in prot:
            print(f"  -> {ds}: protection = {prot['direct'][0]:.3f} - "
                  f"{prot['cot'][0]:.3f} = {prot['direct'][0]-prot['cot'][0]:+.3f}")
            print(f"     exposure-adjusted (per 100 tok): {prot['direct'][1]:.3f} vs "
                  f"{prot['cot'][1]:.3f} = {prot['direct'][1]-prot['cot'][1]:+.3f}")
        print()

print("Caveats: per-token normalisation assumes damage accumulates linearly in")
print("ablated positions, which is crude. acc|ans conditions on an outcome the")
print("treatment affects, so it is descriptive, not a clean causal estimate.")
