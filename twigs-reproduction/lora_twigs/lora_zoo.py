"""Stage 1: build a zoo of small LoRAs on a frozen Qwen (~2B) and measure their properties.

Each LoRA is trained on a mixture of two text pools (pos/neg by default) with a random
mixing ratio, learning rate and step count, so the zoo spans a continuum of behaviours.
Properties are *measured* on the trained adapter (not the mixing label):
  y_sent : mean [log p(pos probe) - log p(neg probe)]  (behavioural attribute we want to control)
  y_loss : held-out LM loss on a neutral pool                (capability / "do no harm")
LoRAs are exported in canonical SVD form (removes the GL(r) gauge symmetry of B@A).

One process per GPU:  python lora_zoo.py --shard 0 --nshards 4 --n 600 --out $ZOO
"""
import argparse, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x.float(), self.A), self.B).to(x.dtype)


def decoder_layers(model):
    """Find the text decoder's layer list (works for CausalLM and Qwen3.5 ConditionalGeneration)."""
    best = None
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and name.endswith("layers") and "visual" not in name and "mtp" not in name:
            if best is None or len(m) > len(best): best = m
    return best


def full_attn_layers(model):
    return [i for i, l in enumerate(decoder_layers(model)) if hasattr(l, "self_attn")]


def load_lm(path, dtype):
    import transformers as T
    kw = dict(torch_dtype=dtype)
    try:
        return T.AutoModelForCausalLM.from_pretrained(path, **kw)
    except Exception as e:
        print("AutoModelForCausalLM failed, trying ImageTextToText:", repr(e)[:200], flush=True)
        return T.AutoModelForImageTextToText.from_pretrained(path, **kw)


def attach(model, layers, targets, r, alpha):
    mods = {}
    L = decoder_layers(model)
    for li in layers:
        attn = L[li].self_attn
        for t in targets:
            lin = getattr(attn, t)
            m = LoRALinear(lin, r, alpha)
            setattr(attn, t, m)
            mods[f"{li}.{t}"] = m
    return mods


def set_delta(mods, deltas):
    """deltas: name -> (U, V) with dW = U @ V (already scaled). Used for evaluation of generated LoRAs."""
    for k, m in mods.items():
        U, V = deltas[k]
        m.B.data.copy_(U.to(m.B) / m.scale); m.A.data.copy_(V.to(m.A))


@torch.no_grad()
def canonical(mods):
    """dW = scale*B@A -> SVD -> U*sqrt(S), sqrt(S)*Vh with deterministic sign. Returns name->(U,V)."""
    out = {}
    for k, m in mods.items():
        dW = m.scale * (m.B.float() @ m.A.float())
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        U, S, Vh = U[:, :m.r], S[:m.r], Vh[:m.r]
        sgn = torch.sign(U[U.abs().argmax(0), torch.arange(m.r)]); sgn[sgn == 0] = 1
        U, Vh = U * sgn, Vh * sgn[:, None]
        rs = S.sqrt()
        out[k] = ((U * rs).cpu().half(), (rs[:, None] * Vh).cpu().half())
    return out


def lm_loss(model, tok, texts, bs=8, maxlen=128):
    tot, n = 0.0, 0
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(model.device)
        lab = b.input_ids.masked_fill(b.attention_mask == 0, -100)
        out = model(**b, labels=lab)
        tot += out.loss.item() * len(texts[i:i + bs]); n += len(texts[i:i + bs])
    return tot / n


@torch.no_grad()
def probe_score(model, tok, probes):
    """probes: list of (prefix, pos_cont, neg_cont). Returns mean logp(pos)-logp(neg) (length-normalised)."""
    def lp(prefix, cont):
        ids_p = tok(prefix, return_tensors="pt").input_ids
        ids_c = tok(cont, return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([ids_p, ids_c], 1).to(model.device)
        logits = model(ids).logits[0, ids_p.shape[1] - 1:-1].float()
        return logits.log_softmax(-1).gather(1, ids_c[0].to(model.device)[:, None]).mean().item()
    return sum(lp(p, a) - lp(p, b) for p, a, b in probes) / len(probes)


@torch.no_grad()
def measure(model, tok, data):
    model.eval()
    return {"y_sent": probe_score(model, tok, data["probes"]),
            "y_loss": lm_loss(model, tok, data["neutral"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--r", type=int, default=4); ap.add_argument("--nlayers", type=int, default=4)
    ap.add_argument("--targets", default="q_proj,v_proj"); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = json.load(open(a.data))  # {"pos":[...], "neg":[...], "neutral":[...], "probes":[[p,pos,neg],...]}
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    dtype = torch.float16
    model = load_lm(a.model, dtype).cuda()
    for p in model.parameters(): p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    layers = full_attn_layers(model)[-a.nlayers:]
    mods = attach(model, layers, a.targets.split(","), a.r, alpha=2 * a.r)
    for m in mods.values(): m.B.data.zero_()
    base = measure(model, tok, data)
    if not all(math.isfinite(v) for v in base.values()):
        raise SystemExit(f"base model measures are not finite in fp16: {base}")
    print(f"[{a.shard}] layers={layers} base={base}", flush=True)
    if a.shard == 0: json.dump({**base, "layers": layers}, open(f"{a.out}/base.json", "w"))
    import orx_run as orx
    todo = [i for i in range(a.shard, a.n, a.nshards)]
    run = orx.progress(total=len(todo), unit="loras", rank=a.shard)

    for done, i in enumerate(todo, 1):
        path = f"{a.out}/lora_{i:05d}.pt"
        if os.path.exists(path): run.step(done); continue
        rng = random.Random(i); torch.manual_seed(i)
        mix = rng.random()                         # fraction of positive text
        lr = 10 ** rng.uniform(-4.0, -2.7)
        steps = rng.choice([25, 50, 100, 150])
        for m in mods.values():
            nn.init.normal_(m.A, std=1 / math.sqrt(m.A.shape[1])); m.B.data.zero_()
        params = [p for m in mods.values() for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        model.train(); t0 = time.time()
        for s in range(steps):
            batch = [rng.choice(data["pos"] if rng.random() < mix else data["neg"]) for _ in range(a.bs)]
            b = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            lab = b.input_ids.masked_fill(b.attention_mask == 0, -100)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**b, labels=lab).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        props = measure(model, tok, data)
        torch.save({"lora": canonical(mods), "props": props,
                    "meta": {"mix": mix, "lr": lr, "steps": steps, "layers": layers, "r": a.r,
                             "train_loss": loss.item(), "secs": time.time() - t0}}, path)
        run.step(done, zoo_y_sent=props["y_sent"], zoo_y_loss=props["y_loss"])
        print(f"[{a.shard}] {i} mix={mix:.2f} lr={lr:.1e} steps={steps} {props} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
