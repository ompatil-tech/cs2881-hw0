import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, LAYER, K = "Qwen/Qwen3-4B", 10, 8

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
model.eval()
tok = AutoTokenizer.from_pretrained(MODEL)
D = model.config.hidden_size
print(f"layers={model.config.num_hidden_layers} hidden={D}")

batch = tok("What is 2+2? Answer:", return_tensors="pt").to("cuda")

# --- Check 1: what does the hook actually receive? ---
info = {}
def probe(mod, inp, out):
    info["is_tensor"] = torch.is_tensor(out)
    if torch.is_tensor(out):
        info["shape"] = tuple(out.shape)
    else:
        info["len"] = len(out)
        info["shapes"] = [tuple(o.shape) if torch.is_tensor(o) else type(o).__name__ for o in out]

h = model.model.layers[LAYER].register_forward_hook(probe)
with torch.no_grad():
    base = model(**batch).logits.float()
h.remove()
print("hook payload:", info)

# --- Check 2: determinism (no hook, twice) ---
with torch.no_grad():
    base2 = model(**batch).logits.float()
print("determinism max|d| =", (base2 - base).abs().max().item())

# --- Build k random orthonormal directions ---
torch.manual_seed(0)
q, _ = torch.linalg.qr(torch.randn(D, K, dtype=torch.float32))
dirs = q.T.to("cuda")                      # [K, D], float32
print("orthonormality err =", (dirs @ dirs.T - torch.eye(K, device="cuda")).abs().max().item())

resid = {}
def make_ablation_hook(dirs):
    def hook(mod, inp, out):
        as_tuple = not torch.is_tensor(out)
        h = out[0] if as_tuple else out
        hf = h.float()
        hf = hf - (hf @ dirs.T) @ dirs                     # remove projection
        resid["proj_norm_after"] = ((hf @ dirs.T).abs().max().item())
        h_new = hf.to(h.dtype)
        return ((h_new,) + tuple(out[1:])) if as_tuple else h_new
    return hook

h = model.model.layers[LAYER].register_forward_hook(make_ablation_hook(dirs))
with torch.no_grad():
    abl = model(**batch).logits.float()
h.remove()

delta = (abl - base).abs().max().item()
print("residual proj after ablation =", resid["proj_norm_after"])
print("max |delta logit| =", delta)

assert delta > 1e-4, "FAIL: ablation did not change the output - hook is not writing back"
assert resid["proj_norm_after"] < 1e-2, "FAIL: projection not actually removed"
print("PASS: hook reads and writes the residual stream correctly")
