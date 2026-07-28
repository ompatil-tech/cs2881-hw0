#!/usr/bin/env python
"""J-space ablation vs chain of thought, across three difficulty levels.

One cell per invocation: (dataset x prompt x ablation). Results are written
incrementally as JSONL so a crashed or timed-out run can be resumed.
"""
import argparse, json, os, re, time, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["gsm8k", "math500", "aime"])
ap.add_argument("--prompt", required=True, choices=["direct", "cot"])
ap.add_argument("--ablation", required=True, choices=["clean", "jspace", "random"])
ap.add_argument("--lo", type=int, default=24)
ap.add_argument("--hi", type=int, default=31)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max_new", type=int, default=0)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--out", required=True)
a = ap.parse_args()

if a.max_new == 0:
    a.max_new = 512 if a.prompt == "cot" else 48
dev = "cuda"

# ---------------- data ----------------
def load_problems():
    if a.dataset == "gsm8k":
        d = load_dataset("openai/gsm8k", "main", split="test")
        src = "openai/gsm8k[main/test]"
        items = [{"q": r["question"],
                  "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
                 for r in d]
    elif a.dataset == "math500":
        d = load_dataset("HuggingFaceH4/MATH-500", split="test")
        src = "HuggingFaceH4/MATH-500[test]"
        items = [{"q": r["problem"], "gold": str(r["answer"]).strip()} for r in d]
    else:
        last = None
        for did in ("HuggingFaceH4/aime_2024", "Maxwell-Jia/AIME_2024"):
            try:
                d = load_dataset(did, split="train"); src = f"{did}[train]"
                break
            except Exception as e:
                last = e
        else:
            raise SystemExit(f"no AIME source: {last}")
        qk = "problem" if "problem" in d.column_names else "Problem"
        ak = "answer" if "answer" in d.column_names else "Answer"
        items = [{"q": r[qk], "gold": str(r[ak]).strip()} for r in d]
    return items[:a.n], src

problems, DATA_SRC = load_problems()
print(f"dataset={a.dataset} source={DATA_SRC} n={len(problems)}", flush=True)

INSTR = {
    "direct": "Give only the final answer. Do not show any working. "
              "End your response with: The answer is \\boxed{...}",
    "cot":    "Think step by step, then give the final answer. "
              "End your response with: The answer is \\boxed{...}",
}

# ---------------- model ----------------
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                             device_map=dev).eval()
tok = AutoTokenizer.from_pretrained(a.model)
WU = model.get_output_embeddings().weight.detach()
NORM = model.model.norm
V, L = WU.shape[0], model.config.num_hidden_layers
EOS = tok.eos_token_id
print(f"layers={L} vocab={V} band=L{a.lo}-{a.hi} k={a.k} "
      f"max_new={a.max_new}", flush=True)

_excl = {"ids": None}

def make_hook(mode, gen):
    def hook(mod, inp, out):
        is_t = torch.is_tensor(out)
        h = out if is_t else out[0]
        if h.shape[1] != 1:            # only ablate generated positions
            return out
        if mode == "jspace":
            sc = F.linear(NORM(h)[0, 0], WU)          # [V]
            cand = sc.topk(a.k + 12).indices
            bad = torch.isin(cand, _excl["ids"])
            sel = cand[torch.argsort(bad.to(torch.uint8), stable=True)][:a.k]
        else:
            sel = torch.randint(0, V, (a.k,), device=h.device, generator=gen)
        M = WU[sel].float().T                          # [D, k]
        Q, _ = torch.linalg.qr(M)
        x = h.float()[0, 0]
        x = x - Q @ (Q.T @ x)
        new = x.view(1, 1, -1).to(h.dtype)
        return new if is_t else ((new,) + tuple(out[1:]))
    return hook

@torch.no_grad()
def run_one(question, gen):
    msgs = [{"role": "user", "content": f"{question}\n\n{INSTR[a.prompt]}"}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids.to(dev)

    # prefill: no ablation on the prompt
    ca = model(ids, use_cache=True)
    abl_cache, abl_logits = ca.past_key_values, ca.logits[0, -1]
    if a.ablation != "clean":
        cc = model(ids, use_cache=True)
        clean_cache, clean_logits = cc.past_key_values, cc.logits[0, -1]
    else:
        clean_cache = clean_logits = None

    out_ids, kls = [], []
    for _ in range(a.max_new):
        if a.ablation == "clean":
            nxt = int(abl_logits.argmax())
        else:
            _excl["ids"] = clean_logits.topk(10).indices
            hs = [model.model.layers[li].register_forward_hook(make_hook(a.ablation, gen))
                  for li in range(a.lo, a.hi + 1)]
            try:
                nxt = int(abl_logits.argmax())
            finally:
                pass
            kls.append(float(F.kl_div(
                F.log_softmax(abl_logits.float(), -1),
                F.log_softmax(clean_logits.float(), -1),
                log_target=True, reduction="sum")))
            for h in hs:
                h.remove()
        if nxt == EOS:
            break
        out_ids.append(nxt)
        t = torch.tensor([[nxt]], device=dev)
        if a.ablation != "clean":
            oc = model(t, past_key_values=clean_cache, use_cache=True)
            clean_cache, clean_logits = oc.past_key_values, oc.logits[0, -1]
            _excl["ids"] = clean_logits.topk(10).indices
            hs = [model.model.layers[li].register_forward_hook(make_hook(a.ablation, gen))
                  for li in range(a.lo, a.hi + 1)]
            try:
                oa = model(t, past_key_values=abl_cache, use_cache=True)
            finally:
                for h in hs:
                    h.remove()
            abl_cache, abl_logits = oa.past_key_values, oa.logits[0, -1]
        else:
            oa = model(t, past_key_values=abl_cache, use_cache=True)
            abl_cache, abl_logits = oa.past_key_values, oa.logits[0, -1]

    return tok.decode(out_ids, skip_special_tokens=True), len(out_ids), kls

# ---------------- scoring ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")

def norm(s):
    s = s.strip().replace(" ", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("$", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".").rstrip("0").rstrip(".") if re.fullmatch(r"-?\d+\.\d+", s) else s

def boxed(t):
    i = t.rfind("\\boxed")
    if i < 0:
        return None
    j = t.find("{", i)
    if j < 0:
        return None
    d = 0
    for p in range(j, len(t)):
        if t[p] == "{": d += 1
        elif t[p] == "}":
            d -= 1
            if d == 0:
                return t[j + 1:p]
    return None

def extract(t):
    b = boxed(t)
    if b is not None:
        return b
    m = NUM.findall(t)
    return m[-1].replace(",", "") if m else None

def correct(pred, gold):
    if pred is None:
        return None
    return norm(pred) == norm(gold)

# ---------------- main loop ----------------
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
done = set()
if os.path.exists(a.out):
    for line in open(a.out):
        try: done.add(json.loads(line)["idx"])
        except Exception: pass
    print(f"resuming, {len(done)} already done", flush=True)

gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
t0 = time.time()
with open(a.out, "a") as f:
    for i, p in enumerate(problems):
        if i in done:
            continue
        txt, ntok, kls = run_one(p["q"], gen)
        pred = extract(txt)
        ok = correct(pred, p["gold"])
        f.write(json.dumps({
            "idx": i, "dataset": a.dataset, "prompt": a.prompt,
            "ablation": a.ablation, "band": [a.lo, a.hi], "k": a.k,
            "data_source": DATA_SRC, "gold": p["gold"], "pred": pred,
            "correct": ok, "parse_ok": pred is not None, "n_tokens": ntok,
            "mean_kl": (sum(kls) / len(kls)) if kls else 0.0,
            "response": txt[-1500:],
        }) + "\n"); f.flush()
        if (i + 1) % 5 == 0 or i == 0:
            el = time.time() - t0
            print(f"[{i+1}/{len(problems)}] {el:.0f}s "
                  f"({el/max(1,i+1-len(done)):.1f}s/prob)", flush=True)
print("done ->", a.out, flush=True)
