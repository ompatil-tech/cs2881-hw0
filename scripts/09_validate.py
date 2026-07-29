#!/usr/bin/env python
"""Cross-check every number claimed in REPORT.md against raw data."""
import json, glob, os, re, math

def cell(path):
    if not os.path.exists(path): return None
    rows = [json.loads(l) for l in open(path)]
    if not rows: return None
    n = len(rows)
    return {"n": n,
            "acc": sum(1 for r in rows if r["correct"] is True)/n,
            "kl": sum(r["mean_kl"] for r in rows)/n,
            "tok": sum(r["n_tokens"] for r in rows)/n,
            "idx": sorted(r["idx"] for r in rows),
            "band": rows[0]["band"],
            "src": rows[0]["data_source"]}

CLAIMS = [
  # (file, field, claimed value, tolerance)
  ("results/gsm8k_cot_clean_L29-34.jsonl",  "acc", 0.920, 0.001),
  ("results/gsm8k_cot_jspace_L29-34.jsonl", "acc", 0.410, 0.001),
  ("results/gsm8k_cot_random_L29-34.jsonl", "acc", 0.940, 0.001),
  ("results/math500_cot_clean_L29-34.jsonl","acc", 0.550, 0.001),
  ("results/math500_cot_jspace_L29-34.jsonl","acc",0.100, 0.001),
  ("results/math500_cot_random_L29-34.jsonl","acc",0.550, 0.001),
  ("results/gsm8k_cot_jspace_L24-31.jsonl", "acc", 0.920, 0.001),
  ("results/gsm8k_cot_jspace_L24-31.jsonl", "kl",  0.426, 0.002),
  ("results/gsm8k_cot_jspace_L29-34.jsonl", "kl",  0.420, 0.002),
  ("results/gsm8k_cot_clean_L29-34.jsonl",  "tok", 267,   1.0),
  ("results/gsm8k_cot_jspace_L29-34.jsonl", "tok", 374,   1.0),
  ("results/gsm8k_direct_clean_cap512_L24-31.jsonl", "acc", 0.920, 0.001),
  ("results/gsm8k_direct_jspace_cap512_L24-31.jsonl","acc", 0.860, 0.001),
  ("results/gsm8k_direct_clean_cap512_L24-31.jsonl", "tok", 122,   1.0),
]
print("=== A1. report claims vs data ===")
bad = 0
for path, field, want, tol in CLAIMS:
    c = cell(path)
    if c is None:
        print(f"  MISSING {path}"); bad += 1; continue
    got = c[field]
    ok = abs(got - want) <= tol
    if not ok: bad += 1
    print(f"  {'OK ' if ok else 'MISMATCH'} {os.path.basename(path):48s} "
          f"{field}: claimed {want} got {got:.4f}")
print(f"  -> {bad} problems\n")

print("=== A2. band field matches filename ===")
for f in sorted(glob.glob("results/*L2*.jsonl") + glob.glob("results/*L29*.jsonl")):
    c = cell(f)
    m = re.search(r"L(\d+)-(\d+)\.jsonl$", f)
    exp = [int(m.group(1)), int(m.group(2))]
    if c["band"] != exp:
        print(f"  MISMATCH {os.path.basename(f)}: recorded {c['band']} expected {exp}")
print("  (silence = all consistent)\n")

print("=== A3. paired indices across conditions ===")
for band in ("L24-31", "L29-34"):
    for ds in ("gsm8k", "math500"):
        for pr in ("cot", "direct"):
            cs = [cell(f"results/{ds}_{pr}_{a}_{band}.jsonl") for a in ("clean","jspace","random")]
            if any(c is None for c in cs): continue
            same = cs[0]["idx"] == cs[1]["idx"] == cs[2]["idx"]
            dup  = any(len(c["idx"]) != len(set(c["idx"])) for c in cs)
            print(f"  {ds:8s} {pr:6s} {band}: paired={same} duplicates={dup} n={[c['n'] for c in cs]}")
print()

print("=== A4. dataset sources ===")
seen = {}
for f in glob.glob("results/*.jsonl"):
    c = cell(f)
    if c: seen.setdefault(c["src"], 0); seen[c["src"]] += 1
for k, v in sorted(seen.items()):
    print(f"  {k:40s} {v} files")
