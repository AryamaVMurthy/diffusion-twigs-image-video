"""Stage 2: Twigs (trunk + stem co-evolving diffusion, loop guidance) over LoRA weights.

Trunk variable x  : canonical LoRA, tokenised into patches  (N tokens x P)
Stem variables y_i: measured scalar properties (y_sent, y_loss)   -- each has its own stem net
Context y_C       : target property values (with dropout so the model is also unconditional)

Methods (same backbone budget):
  cfg   : trunk only, conditioned on y_C, classifier-free guidance weight w
  twigs : trunk + stems; the stem nets denoise y_i AND add a coupling score to the trunk
          (Twigs eq. 8/35: eps_x = eps_theta(x,y_C) + sum_i eps_phi_i(x, y_i, y_C))
"""
import argparse, glob, json, math, os
import torch, torch.nn as nn, torch.nn.functional as F

PROPS = ["y_sent", "y_loss"]


# ---------------------------------------------------------------- data
def flatten_lora(lora, P):
    """name->(U,V) -> tokens [N,P] and layout to invert. Each rank-1 column u_j / row v_j is chunked."""
    toks, layout = [], []
    for k in sorted(lora):
        U, V = lora[k]
        for which, M in (("U", U.float().t()), ("V", V.float())):     # both -> [r, dim]
            r, d = M.shape
            pad = (-d) % P
            Mp = F.pad(M, (0, pad)).view(r, -1, P)
            toks.append(Mp.reshape(-1, P)); layout.append((k, which, r, d, Mp.shape[1]))
    return torch.cat(toks), layout


def unflatten(tokens, layout, P):
    out, i = {}, 0
    for k, which, r, d, nc in layout:
        M = tokens[i:i + r * nc].view(r, nc * P)[:, :d]; i += r * nc
        out.setdefault(k, {})[which] = M
    return {k: (v["U"].t().contiguous(), v["V"].contiguous()) for k, v in out.items()}


class Zoo:
    def __init__(self, path, P=256):
        files = sorted(glob.glob(f"{path}/lora_*.pt"))
        X, Y = [], []
        for f in files:
            d = torch.load(f)
            x, self.layout = flatten_lora(d["lora"], P)
            X.append(x); Y.append([d["props"][p] for p in PROPS])
        self.X, self.Y, self.P = torch.stack(X), torch.tensor(Y), P
        # per-token-position std normalisation (keeps relative scale within a matrix chunk)
        self.xs = self.X.std(dim=(0, 2), keepdim=True).clamp_min(1e-6)[0]   # [N,1]
        self.ym, self.ys = self.Y.mean(0), self.Y.std(0)
        self.Xn, self.Yn = self.X / self.xs, (self.Y - self.ym) / self.ys
        self.xlim = self.Xn.abs().amax(0)                                    # [N,P] per-coordinate range for x0 clamping
        self.ylim = self.Yn.abs().amax(0)

    def stats(self):
        return {"xs": self.xs, "ym": self.ym, "ys": self.ys, "layout": self.layout, "P": self.P,
                "xlim": self.xlim, "ylim": self.ylim}


# ---------------------------------------------------------------- nets
def temb(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class AdaBlock(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D, elementwise_affine=False), nn.LayerNorm(D, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(D, H, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.mod = nn.Linear(D, 6 * D); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, h, c):
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, None].chunk(6, -1)
        a = self.n1(h) * (1 + s1) + b1
        h = h + g1 * self.attn(a, a, a, need_weights=False)[0]
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)


class Cond(nn.Module):
    """embeds t, y_C (with per-property 'present' mask) and optional extra scalars."""
    def __init__(self, D, ncond, nextra=0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D + 2 * ncond + nextra, D), nn.SiLU(), nn.Linear(D, D))
        self.D = D

    def forward(self, t, yc, mask, extra=None):
        z = [temb(t, self.D), yc * mask, mask] + ([extra] if extra is not None else [])
        return self.net(torch.cat(z, -1))


class Trunk(nn.Module):
    def __init__(self, N, P, D, depth, H, ncond, nstem_in=0):
        super().__init__()
        self.inp, self.pos = nn.Linear(P, D), nn.Parameter(torch.randn(N, D) * 0.02)
        self.cond = Cond(D, ncond, nstem_in)
        self.blocks = nn.ModuleList([AdaBlock(D, H) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, P))

    def forward(self, x, t, yc, mask, ystem=None):
        c = self.cond(t, yc, mask, ystem)
        h = self.inp(x) + self.pos
        for b in self.blocks: h = b(h, c)
        return self.out(h)


class Stem(nn.Module):
    """s_phi_i(x_t, y_i,t, y_C): eps for y_i (from a [Y] token) + coupling eps for x (per token)."""
    def __init__(self, N, P, D, depth, H, ncond):
        super().__init__()
        self.inp, self.pos = nn.Linear(P, D), nn.Parameter(torch.randn(N + 1, D) * 0.02)
        self.yin = nn.Linear(1, D)
        self.cond = Cond(D, ncond)
        self.blocks = nn.ModuleList([AdaBlock(D, H) for _ in range(depth)])
        self.out_y = nn.Linear(D, 1)
        self.out_x = nn.Linear(D, P); nn.init.zeros_(self.out_x.weight); nn.init.zeros_(self.out_x.bias)

    def forward(self, x, y, t, yc, mask):
        c = self.cond(t, yc, mask)
        h = torch.cat([self.yin(y[:, None, None]), self.inp(x)], 1) + self.pos
        for b in self.blocks: h = b(h, c)
        return self.out_y(h[:, 0])[:, 0], self.out_x(h[:, 1:])


class Model(nn.Module):
    def __init__(self, method, N, P, D=256, depth=6, H=8, stem_depth=2, nprop=len(PROPS)):
        super().__init__()
        self.method, self.nprop = method, nprop
        if method in ("twigs", "joint"):   # joint: same architecture, trained without the target input
            self.trunk = Trunk(N, P, D, depth, H, nprop, nstem_in=nprop)   # trunk also sees noisy y_i,t
            self.stems = nn.ModuleList([Stem(N, P, D, stem_depth, H, nprop) for _ in range(nprop)])
        else:  # cfg baseline gets the stem budget added to its depth for parameter parity
            self.trunk = Trunk(N, P, D, depth + stem_depth * nprop, H, nprop)

    def forward(self, x, ys, t, yc, mask):
        if self.method in ("twigs", "joint"):
            ex = self.trunk(x, t, yc, mask, ys)
            eys = []
            for i, s in enumerate(self.stems):
                ey, cx = s(x, ys[:, i], t, yc, mask)
                ex = ex + cx; eys.append(ey)
            return ex, torch.stack(eys, 1)
        return self.trunk(x, t, yc, mask), None


# ---------------------------------------------------------------- diffusion (VP, cosine)
def alpha_bar(t): return torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2


def train(a):
    import orx_run as orx
    torch.manual_seed(a.seed)
    zoo = Zoo(a.zoo, a.P)
    n = len(zoo.X); g = torch.Generator().manual_seed(0); perm = torch.randperm(n, generator=g)
    nval = max(1, int(0.1 * n)); tr, va = perm[nval:], perm[:nval]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    N, P = zoo.X.shape[1:]
    model = Model(a.method, N, P, a.D, a.depth).to(dev)
    print(f"{a.method}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params, zoo={n}, tokens={N}x{P}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    X, Y = zoo.Xn.to(dev), zoo.Yn.to(dev)
    run = orx.progress(total=a.iters, unit="iters", rank=a.rank)
    for it in range(a.iters):
        idx = tr[torch.randint(len(tr), (a.bs,))].to(dev)
        x0, y0 = X[idx], Y[idx]
        t = torch.rand(a.bs, device=dev) * 0.999 + 1e-3
        ab = alpha_bar(t)
        ex, ey = torch.randn_like(x0), torch.randn_like(y0)
        xt = ab.sqrt()[:, None, None] * x0 + (1 - ab).sqrt()[:, None, None] * ex
        yt = ab.sqrt()[:, None] * y0 + (1 - ab).sqrt()[:, None] * ey
        mask = (torch.rand_like(y0) > a.pdrop).float()          # which properties are given as context
        if a.method == "joint": mask = torch.zeros_like(y0)    # no target shortcut: learn p(x, y) jointly
        px, py = model(xt, yt, t, y0, mask)
        loss = F.mse_loss(px, ex) + (F.mse_loss(py, ey) if py is not None else 0.0)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 100 == 0: run.step(it + 1, **{f"loss_{a.method}{a.seed}": loss.item()})
        if it % 1000 == 0: print(f"{a.method} s{a.seed} it {it} loss {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():   # validation eps-MSE at fixed noise levels: denoiser quality vs overfitting
        xv, yv = X[va.to(dev)], Y[va.to(dev)]
        for tv in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
            g = torch.Generator(device=dev).manual_seed(1)
            t = torch.full((len(xv),), tv, device=dev); ab = alpha_bar(t)
            ex = torch.randn(xv.shape, device=dev, generator=g); ey = torch.randn(yv.shape, device=dev, generator=g)
            xt = ab.sqrt()[:, None, None] * xv + (1 - ab).sqrt()[:, None, None] * ex
            yt = ab.sqrt()[:, None] * yv + (1 - ab).sqrt()[:, None] * ey
            m = torch.zeros_like(yv) if a.method == "joint" else torch.ones_like(yv)
            px, _ = model(xt, yt, t, yv, m)
            print(f"VAL {a.method} s{a.seed} t={tv} eps_mse={F.mse_loss(px, ex).item():.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(a), "stats": zoo.stats(), "val_idx": va,
                "N": N, "P": P}, f"{a.out}/{a.method}_s{a.seed}.pt")


@torch.no_grad()
def sample(model, N, P, yc, mask, steps=100, w=1.0, dev="cuda", xlim=None, ylim=None):
    """DDIM (eta=0). yc/mask: [B,nprop] normalised targets. Joint trunk+stem update = loop guidance.
    For method 'joint' the target is never an input: the conditioned stems are pinned to the noised
    target path (inpainting) and only the trunk-stem coupling carries the condition to the weights."""
    B = yc.shape[0]
    x = torch.randn(B, N, P, device=dev); y = torch.randn(B, model.nprop, device=dev)
    ts = torch.linspace(0.999, 1e-3, steps + 1, device=dev)
    pin = model.method == "joint"
    if pin:
        eps_pin = torch.randn_like(y); pin_mask = mask.bool(); mask = torch.zeros_like(mask); w = 1.0
    for i in range(steps):
        t, tn = ts[i].expand(B), ts[i + 1].expand(B)
        if pin:
            ab = alpha_bar(t)[:, None]
            y = torch.where(pin_mask, ab.sqrt() * yc + (1 - ab).sqrt() * eps_pin, y)
        ex, ey = model(x, y, t, yc, mask)
        if w != 1.0:   # CFG over the context (applies to both methods)
            ux, uy = model(x, y, t, yc, torch.zeros_like(mask))
            ex = ux + w * (ex - ux)
            if ey is not None: ey = uy + w * (ey - uy)
        ab, abn = alpha_bar(t), alpha_bar(tn)
        x0 = (x - (1 - ab).sqrt()[:, None, None] * ex) / ab.sqrt()[:, None, None]
        if xlim is not None:   # clamp predicted clean weights to the zoo's range, then re-derive eps (stops early-step blow-up)
            x0 = torch.maximum(torch.minimum(x0, xlim), -xlim)
            ex = (x - ab.sqrt()[:, None, None] * x0) / (1 - ab).sqrt()[:, None, None]
        x = abn.sqrt()[:, None, None] * x0 + (1 - abn).sqrt()[:, None, None] * ex
        if ey is not None:
            y0 = (y - (1 - ab).sqrt()[:, None] * ey) / ab.sqrt()[:, None]
            if ylim is not None:
                y0 = torch.maximum(torch.minimum(y0, ylim), -ylim)
                ey = (y - ab.sqrt()[:, None] * y0) / (1 - ab).sqrt()[:, None]
            y = abn.sqrt()[:, None] * y0 + (1 - abn).sqrt()[:, None] * ey
    return x, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoo", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["twigs", "cfg", "joint"], default="twigs")
    ap.add_argument("--P", type=int, default=256); ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--pdrop", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rank", type=int, default=0)
    train(ap.parse_args())
