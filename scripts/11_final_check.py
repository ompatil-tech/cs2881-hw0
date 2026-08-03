#!/usr/bin/env python
"""Pre-submission inspection: every claim, file, and consistency check."""
import json, glob, os, re, subprocess, sys

FAIL, WARN = [], []
def fail(m): FAIL.append(m); print(f"  FAIL  {m}")
def warn(m): WARN.append(m); print(f"  WARN  {m}")
def ok(m):   print(f"  ok    {m}")

print("\n=== 1. required deliverables present ===")
for f in ["report.pdf", "README.md", "REPORT.md", "HYPOTHESIS.md", "DESIGN.md"]:
    ok(f) if os.path.exists(f) else fail(f"missing {f}")
if os.path.exists("report.pdf"):
    sz = os.path.getsize("report.pdf")
    ok(f"report.pdf is {sz/1024:.0f} KB") if sz > 20000 else fail("report.pdf suspiciously small")

print("\n=== 2. figures referenced actually exist ===")
rep = open("REPORT.md", encoding="utf-8").read()
for m in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", rep):
    ok(f"figure {m}") if os.path.exists(m) else fail(f"referenced figure missing: {m}")

print("\n=== 3. no placeholders left in the report ===")
for pat in ["[PENDING", "TODO", "FIXME", "XXX", "placeholder"]:
    if pat.lower() in rep.lower(): fail(f"'{pat}' still in REPORT.md")
if not any(p.lower() in rep.lower() for p in ["[PENDING","TODO","FIXME","XXX"]):
    ok("no placeholders")

print("\n=== 4. report numbers vs raw data ===")
def acc(path):
    if not os.path.exists(path): return None
    r = [json.loads(l) for l in open(path)]
    return sum(1 for x in r if x["correct"] is True)/len(r) if r else None
CLAIMS = [
 ("results/gsm8k_cot_clean_L29-34.jsonl", 0.920), ("results/gsm8k_cot_jspace_L29-34.jsonl", 0.410),
 ("results/gsm8k_cot_random_L29-34.jsonl", 0.940), ("results/math500_cot_clean_L29-34.jsonl", 0.550),
 ("results/math500_cot_jspace_L29-34.jsonl", 0.100), ("results/math500_cot_random_L29-34.jsonl", 0.550),
 ("results/gsm8k_direct_jspace_cap512_L29-34.jsonl", 0.730),
 ("results/math500_direct_jspace_cap512_L29-34.jsonl", 0.310),
 ("results/gsm8k_cot_jspace_cap2048_L29-34.jsonl", 0.400),
 ("results/math500_cot_clean_cap2048_L29-34.jsonl", 0.760),
 ("results/math500_cot_jspace_cap2048_L29-34.jsonl", 0.130),
]
for path, want in CLAIMS:
    got = acc(path)
    if got is None: fail(f"missing data file {path}")
    elif abs(got-want) > 0.0005: fail(f"{os.path.basename(path)}: report says {want}, data says {got:.3f}")
    else: ok(f"{os.path.basename(path)} = {got:.3f}")

print("\n=== 5. every results file is complete and well-formed ===")
for f in sorted(glob.glob("results/*.jsonl")):
    bad = 0; n = 0
    for line in open(f):
        n += 1
        try:
            r = json.loads(line)
            for k in ("idx","correct","n_tokens","mean_kl","response","data_source"): r[k]
        except Exception: bad += 1
    if bad: fail(f"{os.path.basename(f)}: {bad} malformed rows")
    elif "pilot" not in f and n not in (30,100): warn(f"{os.path.basename(f)}: n={n}")
if not FAIL: ok(f"{len(glob.glob('results/*.jsonl'))} result files parsed cleanly")

print("\n=== 6. AIME source stated (required by assignment) ===")
srcs = set()
for f in glob.glob("results/aime*.jsonl"):
    srcs.add(json.loads(open(f).readline())["data_source"])
for s in srcs: ok(f"AIME data used: {s}")
for doc in ("README.md","REPORT.md"):
    t = open(doc, encoding="utf-8").read()
    ok(f"{doc} names aime_2024") if "aime_2024" in t else fail(f"{doc} does not state the AIME set")

print("\n=== 7. scripts parse ===")
import ast
for f in sorted(glob.glob("scripts/*.py")):
    try: ast.parse(open(f).read()); ok(f)
    except SyntaxError as e: fail(f"{f}: {e}")

print("\n=== 8. git state ===")
st = subprocess.run(["git","status","--short"],capture_output=True,text=True).stdout.strip()
ok("working tree clean") if not st else warn(f"uncommitted changes:\n{st}")
lh = subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
rh = subprocess.run(["git","rev-parse","origin/main"],capture_output=True,text=True).stdout.strip()
ok("local and GitHub in sync") if lh==rh else fail(f"NOT synced: local {lh[:8]} remote {rh[:8]}")

print("\n=== 9. no secrets or junk ===")
for f in glob.glob("**/*", recursive=True):
    if os.path.isfile(f):
        b = os.path.basename(f)
        if b.startswith(".env") or "token" in b.lower() or b.endswith(".pem"): fail(f"possible secret: {f}")
        if os.path.getsize(f) > 5_000_000: warn(f"large file {f}: {os.path.getsize(f)/1e6:.1f} MB")
ok("scanned for secrets and oversized files")

print("\n" + "="*60)
print(f"RESULT: {len(FAIL)} failures, {len(WARN)} warnings")
print("="*60)
sys.exit(1 if FAIL else 0)
