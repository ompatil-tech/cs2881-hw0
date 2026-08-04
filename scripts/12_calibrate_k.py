#!/usr/bin/env python
"""k sweep at L24-31, WITHOUT the exclusion rule.

NOTE: this is NOT the same intervention as 02_calibrate_bands.py, which
excludes tokens in the clean model top-10. Superseded by running
02_calibrate_bands.py --k directly; see results/calib_excl_k*.json.
"""
import argparse, json, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--lo", type=int, default=24)
ap.add_argument("--hi", type=int, default=31)
ap.add_argument("--n_chunks", type=int, default=24)
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--target", type=float, default=0.515)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--out", default="results/calibration_k.json")
a = ap.parse_args()

dev = "cuda"; torch.manual_seed(a.seed)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                             device_map=dev).eval()
tok = AutoTokenizer.from_pretrained(a.model)
WU = model.get_output_embeddings().weight.detach(); NORM = model.model.norm
V = WU.shape[0]
print(f"band L{a.lo}-{a.hi} vocab={V} target={a.target}", flush=True)

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
text = "\n\n".join(t for t in ds["text"] if t.strip())[:400000]
ids = tok(text, return_tensors="pt").input_ids[0]
chunks = [ids[i*a.seq_len:(i+1)*a.seq_len] for i in range(a.n_chunks)]
chunks = [c for c in chunks if len(c) == a.seq_len]

def make_hook(k, mode, gen):
    def hook(mod, inp, out):
        is_t = torch.is_tensor(out)
        h = out if is_t else out[0]
        T = h.shape[1]
        if mode == "jspace":
            sc = F.linear(NORM(h)[0], WU)
            sel = sc.topk(k, dim=-1).indices
        else:
            sel = torch.randint(0, V, (T, k), device=h.device, generator=gen)
        M = WU[sel].float().transpose(1, 2)
        Q, _ = torch.linalg.qr(M)
        x = h.float()[0].unsqueeze(-1)
        x = x - Q @ (Q.transpose(1, 2) @ x)
        new = x.squeeze(-1).unsqueeze(0).to(h.dtype)
        return new if is_t else ((new,) + tuple(out[1:]))
    return hook

@torch.no_grad()
def run(chunk, k=None, mode=None, gen=None):
    x = chunk.unsqueeze(0).to(dev); hs = []
    if k:
        for li in range(a.lo, a.hi + 1):
            hs.append(model.model.layers[li].register_forward_hook(make_hook(k, mode, gen)))
    try:
        return model(x).logits[0].float()
    finally:
        for h in hs: h.remove()

top1 = [run(c).argmax(-1) for c in chunks]
print("clean pass done", flush=True)

res = {}
for k in (10, 14, 18, 22, 26, 30, 36, 42, 50):
    row = {}
    for mode in ("jspace", "random"):
        g = torch.Generator(device=dev); g.manual_seed(a.seed)
        ok = tot = 0
        for c, t1 in zip(chunks, top1):
            lg = run(c, k, mode, g)
            ok += (lg.argmax(-1) == t1).sum().item(); tot += t1.numel()
        row[mode] = ok / tot
    res[str(k)] = row
    print(f"k={k:3d}  jspace={row['jspace']:.3f}  random={row['random']:.3f}", flush=True)

best = min(res, key=lambda k: abs(res[k]["jspace"] - a.target))
print(f"\nclosest to {a.target}: k={best} (jspace={res[best]['jspace']:.3f}, "
      f"random={res[best]['random']:.3f})", flush=True)
json.dump({"config": vars(a), "results": res, "matched_k": int(best)},
          open(a.out, "w"), indent=2)
print("wrote", a.out, flush=True)
