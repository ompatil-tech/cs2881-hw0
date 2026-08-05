#!/usr/bin/env python
"""Aggregate results: accuracy, protection, controls, sanity checks."""
import json, glob, math, os
BAND = os.environ.get("BAND", "L24-31")

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0.0, c-h), min(1.0, c+h)

cells = {}
for f in sorted(glob.glob(f"results/*_{BAND}.jsonl")):
    if "cap" in os.path.basename(f): continue   # cap reruns handled by 07
    if "_k" in os.path.basename(f): continue    # k-sweep cells handled by 13
    rows = []
    for line in open(f):
        try: rows.append(json.loads(line))
        except Exception: pass
    if not rows: continue
    r0 = rows[0]; n = len(rows)
    ok = sum(1 for r in rows if r["correct"] is True)
    cells[(r0["dataset"], r0["prompt"], r0["ablation"])] = {
        "n": n, "acc": ok/n, "ci": wilson(ok, n),
        "parse": sum(1 for r in rows if r["parse_ok"])/n,
        "kl": sum(r["mean_kl"] for r in rows)/n,
        "tok": sum(r["n_tokens"] for r in rows)/n}

print(f"\n{'='*76}\nBAND {BAND}\n{'='*76}")
print(f"{'dataset':9s} {'prompt':7s} {'ablation':9s} {'n':>4s} {'acc':>7s} "
      f"{'95% CI':>15s} {'parse':>6s} {'KL':>7s} {'tok':>5s}")
print("-"*76)
for ds in ("gsm8k","math500","aime"):
    for pr in ("direct","cot"):
        for ab in ("clean","jspace","random"):
            c = cells.get((ds,pr,ab))
            if not c:
                print(f"{ds:9s} {pr:7s} {ab:9s}  -- MISSING"); continue
            lo,hi = c["ci"]
            print(f"{ds:9s} {pr:7s} {ab:9s} {c['n']:4d} {c['acc']:7.3f} "
                  f"[{lo:.3f},{hi:.3f}] {c['parse']:6.2f} {c['kl']:7.3f} {c['tok']:5.0f}")
    print()

print(f"{'='*76}\nDROPS AND PROTECTION\n{'='*76}")
print(f"{'dataset':9s} {'ablation':9s} {'drop_direct':>12s} {'drop_cot':>10s} {'protection':>11s}")
print("-"*54)
summ = {}
for ds in ("gsm8k","math500","aime"):
    cd, cc = cells.get((ds,"direct","clean")), cells.get((ds,"cot","clean"))
    if not (cd and cc): continue
    for ab in ("jspace","random"):
        ad, ac = cells.get((ds,"direct",ab)), cells.get((ds,"cot",ab))
        if not (ad and ac): continue
        dd, dc = cd["acc"]-ad["acc"], cc["acc"]-ac["acc"]
        summ[(ds,ab)] = {"drop_direct":dd,"drop_cot":dc,"protection":dd-dc}
        print(f"{ds:9s} {ab:9s} {dd:12.3f} {dc:10.3f} {dd-dc:11.3f}")
print("\nprotection = drop_direct - drop_cot; positive means CoT protected")
print("H2 predicts protection shrinks: gsm8k > math500 > aime")

print(f"\n{'='*76}\nSANITY CHECKS\n{'='*76}")
bad = 0
for (ds,pr,ab),c in cells.items():
    if ab=="clean" and c["kl"] > 1e-9:
        print(f"  FAIL clean KL nonzero {ds}/{pr}: {c['kl']}"); bad+=1
    if ab!="clean" and c["kl"] < 1e-6:
        print(f"  FAIL ablated KL zero {ds}/{pr}/{ab} - hooks not firing"); bad+=1
    if c["parse"] < 0.8:
        print(f"  WARN parse rate {c['parse']:.2f} {ds}/{pr}/{ab}")
for ds in ("gsm8k","math500","aime"):
    c = cells.get((ds,"cot","clean"))
    if c and c["acc"] < 0.05:
        print(f"  WARN clean CoT at floor on {ds} ({c['acc']:.3f}) - "
              f"protection uninterpretable here")
    j, r = summ.get((ds,"jspace")), summ.get((ds,"random"))
    if j and r and j["drop_direct"] <= r["drop_direct"]:
        print(f"  WARN {ds}: random control damages direct as much as jspace "
              f"({r['drop_direct']:.3f} vs {j['drop_direct']:.3f})")
print("  no structural failures" if bad==0 else f"  {bad} structural failure(s)")

json.dump({"band":BAND,
           "_note":("Direct rows come from the retracted 48-token run; this "
                    "script skips the cap512 reruns the report uses. The "
                    "protection rows here are therefore stale - see "
                    "scripts/07_rerun_summary.py and 10_h1_analysis.py, "
                    "which produce the report's H1 table."),
           "cells":{"|".join(k):v for k,v in cells.items()},
           "summary":{"|".join(k):v for k,v in summ.items()}},
          open(f"results/summary_{BAND}.json","w"), indent=2, default=float)
print(f"\nwrote results/summary_{BAND}.json")
