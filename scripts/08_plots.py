#!/usr/bin/env python
"""Two figures: the main effect, and the band comparison."""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 0.0, 0.0
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return p, max(0.0, c-h), min(1.0, c+h)

def load(path):
    if not os.path.exists(path): return None
    rows = [json.loads(l) for l in open(path)]
    if not rows: return None
    n = len(rows); ok = sum(1 for r in rows if r["correct"] is True)
    p, lo, hi = wilson(ok, n)
    return {"acc": p, "lo": lo, "hi": hi, "n": n,
            "kl": sum(r["mean_kl"] for r in rows)/n,
            "tok": sum(r["n_tokens"] for r in rows)/n}

COND = ["clean", "jspace", "random"]
LBL  = ["clean", "J-space\nablation", "random\ncontrol"]
COL  = ["#4C72B0", "#C44E52", "#8C8C8C"]

# ---- Figure 1: main effect, CoT at L29-34 ----
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, ds, title in zip(axes, ["gsm8k", "math500"],
                         ["GSM8K (chain of thought)", "MATH-500 (chain of thought)"]):
    vals, errs = [], [[], []]
    for c in COND:
        d = load(f"results/{ds}_cot_{c}_L29-34.jsonl")
        vals.append(d["acc"] if d else 0)
        errs[0].append((d["acc"]-d["lo"]) if d else 0)
        errs[1].append((d["hi"]-d["acc"]) if d else 0)
    ax.bar(LBL, vals, color=COL, yerr=errs, capsize=4)
    for i, v in enumerate(vals):
        ax.text(i, min(v + errs[1][i] + 0.03, 1.10), f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.18); ax.set_ylabel("accuracy"); ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("J-space ablation collapses chain of thought; a random-direction\nablation at the same layers does not",
             fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig1_main_effect.png", dpi=160)
print("wrote figures/fig1_main_effect.png")

# ---- Figure 2: same perturbation, different outcome ----
bands = ["L24-31", "L29-34"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
x = range(len(bands))

kls = [load(f"results/gsm8k_cot_jspace_{b}.jsonl")["kl"] for b in bands]
a1.bar([f"{b}" for b in bands], kls, color="#55A868", width=0.5)
for i, v in enumerate(kls):
    a1.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
a1.set_ylabel("mean KL (clean vs ablated)")
a1.set_title("Mean KL is similar (but KL is confounded\nwith length, see report)", fontsize=9)
a1.set_ylim(0, max(kls)*1.35); a1.grid(axis="y", alpha=0.3)

w = 0.26
for j, c in enumerate(COND):
    vs = [load(f"results/gsm8k_cot_{c}_{b}.jsonl")["acc"] for b in bands]
    a2.bar([i + (j-1)*w for i in x], vs, width=w, color=COL[j],
           label=LBL[j].replace("\n", " "))
a2.set_xticks(list(x)); a2.set_xticklabels(bands)
a2.set_ylabel("accuracy"); a2.set_ylim(0, 1.30)
a2.set_title("The behavioural effect is not", fontsize=11)
a2.legend(fontsize=8, loc="upper left"); a2.grid(axis="y", alpha=0.3)
fig.suptitle("GSM8K chain of thought: location vs magnitude: see report section 5 for the caveat",
             fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig2_band_comparison.png", dpi=160)
print("wrote figures/fig2_band_comparison.png")
