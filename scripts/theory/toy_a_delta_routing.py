"""Toy (a): value of a stem (Delta), the shuffle-control measurement, and routing gains.

a1  Linear-Gaussian trunk/stem (closed form + Monte-Carlo check):
    - Bayes Delta(t) when the stem's modality is supplied (Prop 1) vs absent (Prop 2)
    - the 'true vs shuffled stem' penalty that R5-THEORY measured, vs the true Delta
    - routing gain G(t) for a pathway-limited trunk that reads the supplied seg through
      a noisy pathway, vs the Bayes trunk (no gain).
a2  Computational routing: 2-mode mixture, affine (under-expressive) trunk, nonlinear
    self-feedback (argmax / soft twig probability). Plus the content-use diagnostic
    (feedback off vs shuffled) of Lemma C.

Run: uv run python scripts/theory/toy_a_delta_routing.py   (~10 s on CPU)
"""
import numpy as np
import pandas as pd

from _common import (C, GVec, OUT, coef, comp_x0hat, cond_cov, cov, mix_x0hat,
                     mse, plt, save, stack, style)

rng = np.random.default_rng(0)
k, d = 4, 16
SIG_N, SIG_C = 0.5, 0.5
A = rng.standard_normal((d, k)) / np.sqrt(k)
u = rng.standard_normal(k)
u /= np.linalg.norm(u)


def model(t, sig_r=1.0):
    g = GVec()
    for name, n in [("z", k), ("n", d), ("eps", d), ("epsy", k), ("eta", 1), ("xi", k)]:
        g.noise(name, n)
    Z, Nn, E, Ey, Eta, Xi = (g.basis(s) for s in ["z", "n", "eps", "epsy", "eta", "xi"])
    x0 = A @ Z + SIG_N * Nn
    y0 = Z  # stem = layout
    xt = (1 - t) * x0 + t * E
    yt = (1 - t) * y0 + t * Ey
    c_text = u[None, :] @ Z + SIG_C * Eta
    c_seg = y0
    h_seg = c_seg + sig_r * Xi  # lossy pathway reading of the supplied seg
    return dict(x0=x0, xt=xt, yt=yt, text=c_text, seg=c_seg, hseg=h_seg)


CSETS = {"none": [], "text": ["text"], "seg": ["seg"], "text+seg": ["text", "seg"]}
ts = np.round(np.linspace(0.02, 0.98, 49), 3)
rows = []
for t in ts:
    m = model(t)
    lam = (1 - t) ** 2 / t**2
    for cname, cs in CSETS.items():
        cobs = [m[c] for c in cs]
        V0 = stack(m["xt"], *cobs)
        V1 = stack(m["xt"], m["yt"], *cobs)
        mse0, mse1 = mse(m["x0"], V0), mse(m["x0"], V1)
        delta = mse0 - mse1
        K = coef(m["x0"], V1)
        Ky = K[:, d : d + k]
        pen = 2 * np.trace(Ky @ cov(m["yt"], m["yt"]) @ Ky.T)
        # unified closed form: Delta = tr[(S_c^-1 + lam I)^-1 - (S_cy^-1 + lam I)^-1]
        Sc = cond_cov(m["x0"], stack(*cobs) if cobs else None)
        Scy = cond_cov(m["x0"], stack(m["yt"], *cobs))
        I = np.eye(d)
        uni = np.trace(np.linalg.inv(np.linalg.inv(Sc) + lam * I) - np.linalg.inv(np.linalg.inv(Scy) + lam * I))
        rows.append(dict(t=t, cond=cname, mse_no_stem=mse0, mse_stem=mse1, delta=delta,
                         delta_unified=uni, shuffle_penalty=pen, rel_delta=delta / mse0))
    for sr in [0.3, 1.0, 3.0]:
        m2 = model(t, sr)
        g_route = mse(m2["x0"], stack(m2["xt"], m2["hseg"])) - mse(m2["x0"], stack(m2["xt"], m2["seg"]))
        rows.append(dict(t=t, cond=f"route_sig{sr}", delta=g_route, mse_no_stem=mse(m2["x0"], stack(m2["xt"], m2["hseg"]))))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/toy_a1_delta_routing.csv", index=False)

# ---- Monte-Carlo check of the closed forms (OLS-trained linear denoisers)
mc = []
N = 40000
for t in [0.35, 0.65, 0.9]:
    m = model(t)
    W = rng.standard_normal((m["x0"].shape[1], 2 * N))
    S = {kk: (v @ W).T for kk, v in m.items()}
    tr_, te = slice(0, N), slice(N, 2 * N)
    for cname in ["text", "seg"]:
        cs = CSETS[cname]
        X0 = np.hstack([S["xt"]] + [S[c] for c in cs])
        X1 = np.hstack([S["xt"], S["yt"]] + [S[c] for c in cs])
        B0 = np.linalg.lstsq(X0[tr_], S["x0"][tr_], rcond=None)[0]
        B1 = np.linalg.lstsq(X1[tr_], S["x0"][tr_], rcond=None)[0]
        e0 = ((X0[te] @ B0 - S["x0"][te]) ** 2).sum(1).mean()
        e1 = ((X1[te] @ B1 - S["x0"][te]) ** 2).sum(1).mean()
        X1s = X1[te].copy()
        X1s[:, d : d + k] = X1s[rng.permutation(N), d : d + k]  # another sample's stem
        es = ((X1s @ B1 - S["x0"][te]) ** 2).sum(1).mean()
        ref = df[(df.t == min(ts, key=lambda s: abs(s - t))) & (df.cond == cname)].iloc[0]
        m_exact = model(t)
        V0 = stack(m_exact["xt"], *[m_exact[c] for c in cs])
        V1 = stack(m_exact["xt"], m_exact["yt"], *[m_exact[c] for c in cs])
        K = coef(m_exact["x0"], V1)[:, d : d + k]
        mc.append(dict(t=t, cond=cname, delta_closed=mse(m_exact["x0"], V0) - mse(m_exact["x0"], V1),
                       delta_mc=e0 - e1,
                       shuffle_closed=2 * np.trace(K @ cov(m_exact["yt"], m_exact["yt"]) @ K.T),
                       shuffle_mc=es - e1))
mcdf = pd.DataFrame(mc)
mcdf.to_csv(f"{OUT}/toy_a1_mc_check.csv", index=False)

# ---- a2: computational routing in a symmetric 2-mode mixture, affine trunk
mu, s0 = 2.0, 0.5
mus, sig0s, pis = np.array([mu, -mu]), np.array([s0, s0]), np.array([0.5, 0.5])
N2 = 200000
rows2 = []
for t in np.round(np.linspace(0.05, 0.95, 19), 3):
    s = np.where(rng.random(N2) < 0.5, 1.0, -1.0)
    x0 = s * mu + s0 * rng.standard_normal(N2)
    xt = (1 - t) * x0 + t * rng.standard_normal(N2)
    vt = (1 - t) ** 2 * s0**2 + t**2
    one = np.ones(N2)
    ell = 2 * (1 - t) * mu * xt / vt  # Bayes log-odds
    feats = {
        "affine(x_t)": np.c_[one, xt],
        "affine(x_t, argmax)": np.c_[one, xt, np.sign(xt)],
        "affine(x_t, twig prob)": np.c_[one, xt, np.tanh(ell / 2)],
    }
    r = dict(t=t, bayes=np.mean((mix_x0hat(xt, t, mus, sig0s, pis) - x0) ** 2))
    for name, F in feats.items():
        b = np.linalg.lstsq(F, x0, rcond=None)[0]
        r[name] = np.mean((F @ b - x0) ** 2)
    rows2.append(r)
df2 = pd.DataFrame(rows2)
df2.to_csv(f"{OUT}/toy_a2_computational_routing.csv", index=False)

# ---- Lemma C check: content-use diagnostic (feedback off vs shuffled)
t = 0.6
pis_a = np.array([0.7, 0.3])
s = np.where(rng.random(N2) < 0.7, 1.0, -1.0)
x0 = s * mu + s0 * rng.standard_normal(N2)
xt = (1 - t) * x0 + t * rng.standard_normal(N2)
lem = []
for chan, yhat, intercept in [
    ("argmax content, with intercept", np.sign(xt), True),
    ("content-free channel used as bias (no intercept)", 1.0 + 0.05 * rng.standard_normal(N2), False),
]:
    F = np.c_[np.ones(N2), xt, yhat] if intercept else np.c_[xt, yhat]
    b = np.linalg.lstsq(F, x0, rcond=None)[0]
    by = b[-1]
    base = np.mean((F @ b - x0) ** 2)
    Fs = F.copy(); Fs[:, -1] = yhat[rng.permutation(N2)]
    Fo = F.copy(); Fo[:, -1] = 0.0
    lem.append(dict(channel=chan, mse=base,
                    shuffle_penalty=np.mean((Fs @ b - x0) ** 2) - base,
                    shuffle_pred=2 * by**2 * yhat.var(),
                    off_penalty=np.mean((Fo @ b - x0) ** 2) - base,
                    off_pred=by**2 * np.mean(yhat**2)))
lemdf = pd.DataFrame(lem)
lemdf.to_csv(f"{OUT}/toy_a2_content_use.csv", index=False)

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axs[0]
for i, c in enumerate(["none", "text", "seg", "text+seg"]):
    sub = df[df.cond == c]
    ax.plot(sub.t, sub.delta, color=C[i], lw=2, label=c)
style(ax, "Bayes Δ(t) by supplied conditions", "t (noise level)", "Δ = MSE drop from the stem")
ax.legend(fontsize=7.5, frameon=False, title="supplied", title_fontsize=7.5)
ax = axs[1]
sub = df[df.cond == "text"]
ax.plot(sub.t, sub.delta, color=C[0], lw=2, label="true Δ")
ax.plot(sub.t, sub.shuffle_penalty, color=C[1], lw=2, label="shuffle penalty (measured quantity)")
ax.plot(sub.t, sub.shuffle_penalty / 2, color=C[1], lw=1.2, ls="--", label="shuffle penalty / 2 (≥ Δ)")
style(ax, "Text supplied: Δ vs the shuffle control", "t", "MSE")
ax.legend(fontsize=7.5, frameon=False)
ax = axs[2]
for i, sr in enumerate([0.3, 1.0, 3.0]):
    sub = df[df.cond == f"route_sig{sr}"]
    ax.plot(sub.t, sub.delta, color=C[i], lw=2, label=f"pathway noise σ_r={sr}")
sub = df[df.cond == "text"]
ax.plot(sub.t, sub.delta, color="#888888", lw=1.2, ls=":", label="Δ(t) of an unsupplied stem (text)")
style(ax, "Routing gain G(t) of a supplied seg (limited trunk)", "t", "MSE drop")
ax.legend(fontsize=7.5, frameon=False)
save(fig, "toy_a1_delta_routing.png")

fig, ax = plt.subplots(figsize=(5.2, 3.6))
for i, name in enumerate(["affine(x_t, argmax)", "affine(x_t, twig prob)"]):
    ax.plot(df2.t, df2["affine(x_t)"] - df2[name], color=C[i], lw=2, label=f"gain of {name}")
ax.plot(df2.t, df2["affine(x_t)"] - df2["bayes"], color="#888888", lw=1.2, ls="--", label="ceiling: affine − Bayes")
style(ax, "Computational routing (2-mode mixture, affine trunk)", "t", "MSE drop from self-feedback")
ax.legend(fontsize=7.5, frameon=False)
save(fig, "toy_a2_computational_routing.png")

pd.set_option("display.width", 200)
print(df[df.cond.isin(["none", "text", "seg", "text+seg"])].groupby("cond").apply(
    lambda g: pd.Series(dict(max_delta=g.delta.max(), t_peak=g.t[g.delta.idxmax()],
                             max_rel=g.rel_delta.max(),
                             max_abs_uni_err=(g.delta - g.delta_unified).abs().max(),
                             pen_over_delta_at_peak=g.shuffle_penalty[g.delta.idxmax()] / max(g.delta.max(), 1e-12),
                             t_peak_penalty=g.t[g.shuffle_penalty.idxmax()]))).to_string())
for sr in [0.3, 1.0, 3.0]:
    sub = df[df.cond == f"route_sig{sr}"]
    print(f"route sig_r={sr}: G(t=.1)={sub.delta.iloc[4]:.4f} G(t=.5)={sub.delta.iloc[24]:.4f} G(t=.98)={sub.delta.iloc[-1]:.4f} monotone={np.all(np.diff(sub.delta.values) >= -1e-12)}")
print(mcdf.round(5).to_string())
print(df2.round(4).to_string())
print(lemdf.round(4).to_string())
