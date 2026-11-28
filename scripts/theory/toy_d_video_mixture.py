"""Toy (d): copy-source failure of a video editor as a mixture posterior; a silhouette
stem fed back as a mask condition shifts the mode weights.

1-D target position x of the moved object (source position 0).
Editor prior (inherited 'next frame ~ this frame'): pi_s N(0, s_s^2) + (1-pi_s) N(0, s_m^2).
Data: edits always move: x* ~ N(0, s_m^2) restricted to |x*| > 0.5.
Condition (pose/text): c = x* + N(0, s_c^2), read by the editor through an attenuated
pathway = tempered likelihood N(c; x, s_c^2)^beta.
Loop: the twig re-encodes c as a mask, fed with weight w -> precision (beta + w)/s_c^2.
Oracle mask: an extra sharp likelihood N(x*; x, s_o^2).

Run: uv run python scripts/theory/toy_d_video_mixture.py   (~20 s)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from _common import C, OUT, mix_x0hat, plt, save, style

rng = np.random.default_rng(3)
PI_S, S_S, S_M, S_C, S_O, BETA = 0.5, 0.1, 1.5, 0.7, 0.05, 0.3
R_COPY = 0.3  # 'collapse' = sample within 0.3 of the source position
N, NSTEP = 40000, 100
TS = 1 - np.arange(NSTEP + 1) / NSTEP


def data(n):
    x = np.empty(0)
    while len(x) < n:
        z = S_M * rng.standard_normal(2 * n)
        x = np.r_[x, z[np.abs(z) > 0.5]]
    x = x[:n]
    return x, x + S_C * rng.standard_normal(n)


def posterior(c, prec_c, xstar=None, prec_o=0.0):
    """Posterior mixture params (N,2): weights, means, sds. Likelihoods: N(c; x, 1/prec_c), N(x*; x, 1/prec_o)."""
    P = prec_c + prec_o
    m_l = (prec_c * c + (prec_o * xstar if prec_o > 0 else 0.0)) / P  # combined likelihood mean
    tau2 = 1.0 / P
    sk2 = np.array([S_S**2, S_M**2])
    pis = np.array([PI_S, 1 - PI_S])
    logw = np.log(pis) - 0.5 * m_l[:, None] ** 2 / (sk2 + tau2) - 0.5 * np.log(sk2 + tau2)
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    mk = sk2 / (sk2 + tau2) * m_l[:, None]
    sd = np.sqrt(sk2 * tau2 / (sk2 + tau2)) * np.ones_like(mk)
    return w, mk, sd


def p_collapse(w, mk, sd):
    return (w * (norm.cdf((R_COPY - mk) / sd) - norm.cdf((-R_COPY - mk) / sd))).sum(1)


def sample(params_before, params_after=None, t_s=0.0):
    x = rng.standard_normal(N)
    for j in range(NSTEP):
        t, h = TS[j], TS[j] - TS[j + 1]
        w, mk, sd = params_after if (params_after is not None and t <= t_s + 1e-9) else params_before
        x0h = mix_x0hat(x, t, mk, sd, w)
        x = x - h * (x - x0h) / t
    return x


xs, c = data(N)
rows = []
for name, beta, w_loop, oracle in [
    ("Bayes editor (beta=1), no loop", 1.0, 0.0, False),
    (f"limited editor (beta={BETA}), no loop", BETA, 0.0, False),
    (f"limited + twig loop w*=1-beta={1-BETA:.1f}", BETA, 1 - BETA, False),
    ("limited + twig loop w=2", BETA, 2.0, False),
    ("limited + oracle mask", BETA, 0.0, True),
]:
    prm = posterior(c, (beta + w_loop) / S_C**2, xs, 1 / S_O**2 if oracle else 0.0)
    pc_closed = float(p_collapse(*prm).mean())
    w_stay = float(prm[0][:, 0].mean())
    x = sample(prm)
    rows.append(dict(setting=name, w_stay_mean=w_stay, collapse_closed=pc_closed,
                     collapse_sampled=float(np.mean(np.abs(x) < R_COPY)),
                     rmse_to_target=float(np.sqrt(np.mean((x - xs) ** 2)))))
df = pd.DataFrame(rows)

# w sweep
ws = np.round(np.linspace(0, 3, 31), 2)
sw = []
for w_loop in ws:
    prm = posterior(c, (BETA + w_loop) / S_C**2)
    x = sample(prm) if w_loop in (0.0, 0.7, 1.5, 3.0) else None
    sw.append(dict(w=w_loop, collapse_closed=float(p_collapse(*prm).mean()),
                   collapse_sampled=float(np.mean(np.abs(x) < R_COPY)) if x is not None else np.nan,
                   rmse=float(np.sqrt(np.mean((x - xs) ** 2))) if x is not None else np.nan,
                   post_sd_move=float(prm[2][:, 1].mean())))
swdf = pd.DataFrame(sw)

# late loop start (commitment): tempered posterior before t_s, loop posterior after
pre = posterior(c, BETA / S_C**2)
post = posterior(c, 1.0 / S_C**2)
ls = []
for t_s in np.round(np.arange(0.1, 1.0001, 0.1), 2):
    x = sample(pre, post, t_s)
    ls.append(dict(t_s=t_s, collapse_sampled=float(np.mean(np.abs(x) < R_COPY))))
lsdf = pd.DataFrame(ls)

df.to_csv(f"{OUT}/toy_d_video_settings.csv", index=False)
swdf.to_csv(f"{OUT}/toy_d_video_wsweep.csv", index=False)
lsdf.to_csv(f"{OUT}/toy_d_video_loopstart.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axs[0]
xx = np.linspace(-4, 4, 801)
i0 = int(np.argmin(np.abs(c - 1.2)))  # one example condition
for i, (lab, prec) in enumerate([("editor (β=0.3)", BETA / S_C**2), ("+ twig loop w=0.7", 1 / S_C**2)]):
    w, mk, sd = (a[0] for a in posterior(c[i0:i0 + 1], prec))
    dens = sum(w[k] * norm.pdf(xx, mk[k], sd[k]) for k in range(2))
    ax.plot(xx, dens, color=C[i], lw=2, label=f"{lab}: P(stay)={w[0]:.2f}")
ax.axvline(xs[i0], color="#888888", ls="--", lw=1, label="true target")
ax.set_ylim(0, 2.5)
style(ax, f"Posterior over target position (c={c[i0]:.2f})", "target position x", "density")
ax.legend(fontsize=7, frameon=False)
ax = axs[1]
ax.plot(swdf.w, swdf.collapse_closed, color=C[0], lw=2, label="copy-source rate (closed form)")
sub = swdf.dropna()
ax.plot(sub.w, sub.collapse_sampled, "o", color=C[0], ms=6, mec="white", label="sampler (PF-ODE)")
ax.axvline(1 - BETA, color="#888888", ls=":", lw=1, label="w* = 1 − β")
ax.axhline(df.collapse_closed.iloc[0], color=C[1], ls="--", lw=1, label="Bayes editor (β=1)")
style(ax, "Copy-source rate vs loop scale w", "loop scale w", "P(|x| < 0.3)")
ax.legend(fontsize=7, frameon=False)
ax = axs[2]
ax.plot(lsdf.t_s, lsdf.collapse_sampled, color=C[0], lw=2, marker="o", ms=4, label="loop (w=0.7) from t_s")
ax.axhline(df.collapse_closed.iloc[1], color="#888888", ls="--", lw=1, label="no loop")
ax.axhline(df.collapse_closed.iloc[2], color=C[1], ls="--", lw=1, label="loop from the start")
style(ax, "Mode commitment: late loop cannot switch mode", "loop start t_s (larger = earlier)", "copy-source rate")
ax.legend(fontsize=7, frameon=False)
save(fig, "toy_d_video_mixture.png")

pd.set_option("display.width", 200)
print(df.round(4).to_string()); print(swdf.round(4).to_string()); print(lsdf.round(4).to_string())
