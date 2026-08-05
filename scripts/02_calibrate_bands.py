#!/usr/bin/env python
"""Calibrate ablation layer bands by top-1 agreement on generic text.
No math data is used here on purpose: the band must not be chosen by
looking at the outcome we hope to find. Targets follow the paper's
strengths: light ~0.87, medium ~0.75, heavy ~0.65.
"""
import argparse, json, time, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--n_chunks", type=int, default=24)
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--bands", default="24-31",
                help="comma-separated lo-hi pairs, e.g. 17-26,24-31,29-34")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--out", default="results/calibration.json")
a = ap.parse_args()

dev = "cuda"
torch.manual_seed(a.seed)

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                             device_map=dev)
model.eval()
tok = AutoTokenizer.from_pretrained(a.model)
L = model.config.num_hidden_layers
WU = model.get_output_embeddings().weight.detach()
NORM = model.model.norm
V = WU.shape[0]
print(f"layers={L} hidden={model.config.hidden_size} vocab={V}", flush=True)

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
text = "\n\n".join(t for t in ds["text"] if t.strip())[:400000]
ids = tok(text, return_tensors="pt").input_ids[0]
chunks = [ids[i*a.seq_len:(i+1)*a.seq_len] for i in range(a.n_chunks)]
chunks = [c for c in chunks if len(c) == a.seq_len]
print(f"{len(chunks)} chunks x {a.seq_len} tokens", flush=True)

BANDS = {}
for spec in a.bands.split(","):
    lo, hi = (int(x) for x in spec.split("-"))
    BANDS[f"L{lo}-{hi}"] = (lo, min(hi, L-1))

def make_hook(excl, mode, gen):
    def hook(mod, inp, out):
        is_t = torch.is_tensor(out)
        h = out if is_t else out[0]
        T = h.shape[1]
        if mode == "jspace":
            sc = F.linear(NORM(h)[0], WU)
            cand = sc.topk(a.k + 12, dim=-1).indices
            bad = (cand.unsqueeze(-1) == excl.unsqueeze(1)).any(-1)
            order = torch.argsort(bad.to(torch.uint8), dim=-1, stable=True)
            sel = torch.gather(cand, 1, order[:, :a.k])
        else:
            sel = torch.randint(0, V, (T, a.k), device=h.device, generator=gen)
        M = WU[sel].float().transpose(1, 2)
        Q, _ = torch.linalg.qr(M)
        x = h.float()[0].unsqueeze(-1)
        x = x - Q @ (Q.transpose(1, 2) @ x)
        new = x.squeeze(-1).unsqueeze(0).to(h.dtype)
        return new if is_t else ((new,) + tuple(out[1:]))
    return hook

@torch.no_grad()
def run(chunk, band=None, mode=None, gen=None, excl=None):
    x = chunk.unsqueeze(0).to(dev)
    hs = []
    if band:
        for li in range(band[0], band[1] + 1):
            hs.append(model.model.layers[li].register_forward_hook(
                make_hook(excl, mode, gen)))
    try:
        return model(x).logits[0].float()
    finally:
        for h in hs:
            h.remove()

t0 = time.time()
top1, top10 = [], []
for c in chunks:
    lg = run(c)
    top1.append(lg.argmax(-1))
    top10.append(lg.topk(10, -1).indices)
print(f"clean pass done in {time.time()-t0:.0f}s", flush=True)

res = {}
for name, band in BANDS.items():
    row = {"band": list(band), "n_layers": band[1] - band[0] + 1}
    for mode in ("jspace", "random"):
        g = torch.Generator(device=dev); g.manual_seed(a.seed)
        ok = tot = 0
        for c, t1, t10 in zip(chunks, top1, top10):
            lg = run(c, band, mode, g, t10)
            ok += (lg.argmax(-1) == t1).sum().item()
            tot += t1.numel()
        row[mode] = ok / tot
    res[name] = row
    print(f"{name:10s} n={row['n_layers']:2d}  jspace={row['jspace']:.3f}  "
          f"random={row['random']:.3f}   ({time.time()-t0:.0f}s)", flush=True)

picks = {}
for lab, tgt in (("light", 0.87), ("medium", 0.75), ("heavy", 0.65)):
    b = min(res, key=lambda n: abs(res[n]["jspace"] - tgt))
    picks[lab] = {"name": b, "target": tgt, **res[b]}
    print(f"{lab:7s} target {tgt} -> {b}  jspace={res[b]['jspace']:.3f}  "
          f"random={res[b]['random']:.3f}", flush=True)

json.dump({"config": vars(a), "n_layers": L, "results": res, "picks": picks},
          open(a.out, "w"), indent=2)
print("wrote", a.out, flush=True)
