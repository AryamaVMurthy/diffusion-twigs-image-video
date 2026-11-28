"""Toy (c): discrete loop along the sampling trajectory: start time, readout, lock-in.

c1  Two-mode mixture x0 ~ 0.7 N(+2, .5^2) + 0.3 N(-2, .5^2). The trunk is LIMITED: an
    affine denoiser (cannot represent the mixture, so alone it makes 'hybrids'
    between the modes). Its class-conditional pathway E[x0 | x_t, k] is exact (the
    pathway it reads well). At loop start t_s a twig reads the mode label from x_t
    and the trunk switches to the conditional pathway (routing). Readouts: argmax
    (hard), posterior sample, argmax re-read every step, and a noisy twig. We compare
    final-sample quality (W1, mode frequencies, hybrid rate) with the per-step
    risk rule of Theorem S.
c2  Gaussian layout x0 = z + u: posterior-mean plug-in loops shrink layout variance by
    exactly Var(z | x_{t_s}) (Prop. L2), and repeated re-reads contract further.

Run: uv run python scripts/theory/toy_c_loop_start.py   (~30 s)
"""
import numpy as np
import pandas as pd

from _common import (C, OUT, comp_x0hat, mix_resp, mix_x0hat, plt, save, style, w1_1d)

rng = np.random.default_rng(2)
MU = np.array([2.0, -2.0]); S0 = np.array([0.5, 0.5]); PI = np.array([0.7, 0.3])
VAR0 = (PI * (S0**2 + MU**2)).sum() - (PI * MU).sum() ** 2
M0 = (PI * MU).sum()
NSTEP = 100
TS = 1 - np.arange(NSTEP + 1) / NSTEP  # 1 -> 0
N = 60000
SIG_TWIG_NOISY = 1.0


def lin_x0hat(x, t):
    vx = (1 - t) ** 2 * VAR0 + t**2
    return M0 + (1 - t) * VAR0 / vx * (x - (1 - t) * M0)


def true_samples(n):
    k = (rng.random(n) < PI[1]).astype(int)
    return MU[k] + S0[k] * rng.standard_normal(n), k


def read(x, t, mode):
    if mode == "noisy":
        x = x + SIG_TWIG_NOISY * rng.standard_normal(len(x))
    r = mix_resp(x, t, MU, S0, PI)
    if mode == "sample":
        return (rng.random(len(x)) > r[:, 0]).astype(int)
    return r.argmax(1)


def sample(t_s, mode, trunk="linear"):
    x = rng.standard_normal(N)
    lab = None
    first = None
    switches = np.zeros(N, dtype=int)
    for j in range(NSTEP):
        t, h = TS[j], TS[j] - TS[j + 1]
        if mode != "none" and t <= t_s + 1e-9:
            if lab is None:
                lab = read(x, t, "noisy" if mode == "noisy" else ("sample" if mode == "sample" else "hard"))
                first = lab.copy()
            elif mode == "reread":
                new = read(x, t, "hard"); switches += new != lab; lab = new
            x0h = comp_x0hat(x, t, MU, S0)[np.arange(N), lab]
        elif trunk == "bayes":
            x0h = mix_x0hat(x, t, MU, S0, PI)
        else:
            x0h = lin_x0hat(x, t)
        x = x - h * (x - x0h) / t
    out = dict(x=x)
    if first is not None:
        out["lockin_final_eq_first"] = float(np.mean(lab == first))
        out["switch_rate"] = float(np.mean(switches > 0))
    return out


ref, _ = true_samples(N)


GRID = np.linspace(-6, 6, 481)
DX = GRID[1] - GRID[0]
P0 = (PI[None] * np.exp(-0.5 * (GRID[:, None] - MU) ** 2 / S0**2) / np.sqrt(2 * np.pi * S0**2)).sum(1)


def kl_hist(x):
    """KL(law of x || p0) from a histogram (bins = GRID cells), small-count floor."""
    h, _ = np.histogram(x, bins=np.r_[GRID - DX / 2, GRID[-1] + DX / 2])
    q = (h + 0.5) / (h.sum() + 0.5 * len(h)) / DX
    return float(np.sum(q * np.log(q / np.maximum(P0, 1e-300)) * DX))


def metrics(x):
    hyb = np.min(np.abs(x[:, None] - MU[None]), 1) > 3 * S0[0]
    return dict(W1=w1_1d(x, ref), p_major=float(np.mean(x > 0)), mode_err=abs(float(np.mean(x > 0)) - PI[0]),
                hybrid=float(np.mean(hyb)), KL_hist=kl_hist(x))


rows = []
base_lin = metrics(sample(0, "none")["x"])
base_bayes = metrics(sample(0, "none", trunk="bayes")["x"])
rows.append(dict(mode="no loop (affine trunk)", t_s=np.nan, **base_lin))
rows.append(dict(mode="no loop (Bayes trunk)", t_s=np.nan, **base_bayes))
tgrid = np.round(np.arange(0.05, 0.96, 0.05), 2)
for mode in ["hard", "sample", "reread", "noisy"]:
    for t_s in tgrid:
        o = sample(t_s, mode)
        rows.append(dict(mode=mode, t_s=t_s, **metrics(o["x"]),
                         lockin=o.get("lockin_final_eq_first"), switch_rate=o.get("switch_rate")))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/toy_c1_loop_start.csv", index=False)

# ---- per-step risks under the forward marginal (Theorem S)
risk = []
for t in np.round(np.arange(0.02, 0.99, 0.02), 2):
    x0, k = true_samples(200000)
    xt = (1 - t) * x0 + t * rng.standard_normal(len(x0))
    R_none = np.mean((lin_x0hat(xt, t) - x0) ** 2)
    ch = comp_x0hat(xt, t, MU, S0)
    R_or = np.mean((ch[np.arange(len(x0)), k] - x0) ** 2)
    out = dict(t=t, R_none=R_none, R_oracle=R_or)
    for mode in ["hard", "noisy"]:
        lab = read(xt, t, mode)
        out[f"R_fed_{mode}"] = np.mean((ch[np.arange(len(x0)), lab] - x0) ** 2)
        out[f"eps_{mode}"] = np.mean(lab != k)
    out["G"] = R_none - R_or
    risk.append(out)
rk = pd.DataFrame(risk)
rk.to_csv(f"{OUT}/toy_c1_step_risks.csv", index=False)


def predicted_start(mode):
    gain = (rk.R_none - rk[f"R_fed_{mode}"]).values
    V = np.cumsum(gain * 0.02)  # integrated per-step net value of starting at t_s
    window = rk.t.values[np.argmax(gain < 0)] if (gain < 0).any() else 1.0
    return float(rk.t.values[V.argmax()]), float(window)


summ = []
for mode in ["hard", "noisy"]:
    sub = df[df["mode"] == mode]
    pi, pw = predicted_start(mode)
    summ.append(dict(readout=mode, empirical_best_t_s_W1=float(sub.t_s.values[sub.W1.values.argmin()]),
                     best_W1=float(sub.W1.min()), predicted_t_s_integrated=pi, first_t_where_loop_hurts=pw))
# ---- Theorem K: KL(x0_gen || p0) <= KL(q_ts || p_ts) + E_q KL(readout || posterior)
def pdf_mix_t(x, t):
    v = (1 - t) ** 2 * S0**2 + t**2
    return (PI * np.exp(-0.5 * (x[:, None] - (1 - t) * MU) ** 2 / v) / np.sqrt(2 * np.pi * v)).sum(1)


bnd = []
xs = np.linspace(-9, 9, 3601); dxs = xs[1] - xs[0]
for t_s in tgrid:
    vq = (1 - t_s) ** 2 * VAR0 + t_s**2
    q = np.exp(-0.5 * (xs - (1 - t_s) * M0) ** 2 / vq) / np.sqrt(2 * np.pi * vq)
    p = pdf_mix_t(xs, t_s)
    kl_traj = float(np.sum(q * np.log(np.maximum(q, 1e-300) / np.maximum(p, 1e-300))) * dxs)
    r = mix_resp(xs, t_s, MU, S0, PI)
    kl_hard = -np.log(np.maximum(r.max(1), 1e-300))
    # noisy twig label law: average argmax over the twig's input noise
    zz = rng.standard_normal(256)
    rn = np.zeros_like(r)
    for z_ in zz:
        lab = mix_resp(xs + SIG_TWIG_NOISY * z_, t_s, MU, S0, PI).argmax(1)
        rn[np.arange(len(xs)), lab] += 1 / len(zz)
    kl_noisy = np.sum(np.where(rn > 0, rn * np.log(np.maximum(rn, 1e-300) / np.maximum(r, 1e-300)), 0), 1)
    row = dict(t_s=t_s, KL_traj=kl_traj, readKL_hard=float(np.sum(q * kl_hard) * dxs),
               readKL_noisy=float(np.sum(q * kl_noisy) * dxs), readKL_sample=0.0)
    for m in ["hard", "noisy", "sample"]:
        row[f"bound_{m}"] = row["KL_traj"] + row[f"readKL_{m}"]
        row[f"KL_emp_{m}"] = float(df[(df["mode"] == m) & (np.isclose(df.t_s, t_s))].KL_hist.iloc[0])
    bnd.append(row)
bd = pd.DataFrame(bnd)
bd.to_csv(f"{OUT}/toy_c1_kl_bound.csv", index=False)
for s_ in summ:
    m = s_["readout"]
    s_["predicted_t_s_KLbound"] = float(bd.t_s.values[bd[f"bound_{m}"].values.argmin()])
    s_["empirical_best_t_s_KL"] = float(bd.t_s.values[bd[f"KL_emp_{m}"].values.argmin()])
sub = df[df["mode"] == "sample"]
summ.append(dict(readout="sample", empirical_best_t_s_W1=float(sub.t_s.values[sub.W1.values.argmin()]),
                 best_W1=float(sub.W1.min()), predicted_t_s_integrated=np.nan, first_t_where_loop_hurts=np.nan,
                 predicted_t_s_KLbound=float(bd.t_s.values[bd.bound_sample.values.argmin()]),
                 empirical_best_t_s_KL=float(bd.t_s.values[bd.KL_emp_sample.values.argmin()])))
sm = pd.DataFrame(summ)
sm.to_csv(f"{OUT}/toy_c1_start_summary.csv", index=False)

# ---- c2: Gaussian posterior-mean plug-in (variance shrinkage, Prop. L2)
SU2 = 0.25
rows3 = []
for t_s in [0.2, 0.4, 0.6, 0.8, 0.95]:
    for mode in ["plugin_once", "plugin_reread", "sampled_once"]:
        x = rng.standard_normal(N)
        c = None
        for j in range(NSTEP):
            t, h = TS[j], TS[j] - TS[j + 1]
            vx = (1 - t) ** 2 * (1 + SU2) + t**2
            kz = (1 - t) / vx  # E[z|x_t] = kz x_t ; Var(z|x_t) = 1 - (1-t) kz
            if t <= t_s + 1e-9:
                if c is None or mode == "plugin_reread":
                    c = kz * x
                    if mode == "sampled_once" and j >= 0:
                        c = c + np.sqrt(1 - (1 - t) * kz) * rng.standard_normal(N)
                vu = (1 - t) ** 2 * SU2 + t**2
                x0h = c + (1 - t) * SU2 / vu * (x - (1 - t) * c)
            else:
                x0h = (1 - t) * (1 + SU2) / vx * x
            x = x - h * (x - x0h) / t
        ts_ = t_s
        vx = (1 - ts_) ** 2 * (1 + SU2) + ts_**2
        kz = (1 - ts_) / vx
        vu = (1 - ts_) ** 2 * SU2 + ts_**2
        coefx = kz * (1 - np.sqrt(SU2) * (1 - ts_) / np.sqrt(vu)) + np.sqrt(SU2) / np.sqrt(vu)
        pred = coefx**2 * vx if mode == "plugin_once" else (1 + SU2 if mode == "sampled_once" else np.nan)
        rows3.append(dict(t_s=t_s, mode=mode, var_x0_gen=float(x.var()), var_pred=pred, var_true=1 + SU2,
                          var_layout_c=float(c.var()), layout_pred_once=1 - (1 - (1 - ts_) * kz)))
g3 = pd.DataFrame(rows3)
g3.to_csv(f"{OUT}/toy_c2_gaussian_plugin.csv", index=False)

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 4, figsize=(17.5, 3.6))
ax = axs[0]
for i, mode in enumerate(["hard", "sample", "reread", "noisy"]):
    sub = df[df["mode"] == mode]
    ax.plot(sub.t_s, sub.W1, color=C[i], lw=2, marker="o", ms=3, label={"hard": "argmax once", "sample": "posterior sample once",
            "reread": "argmax re-read every step", "noisy": f"noisy twig (σ={SIG_TWIG_NOISY}) argmax"}[mode])
ax.axhline(base_lin["W1"], color="#888888", ls="--", lw=1, label="no loop (affine trunk)")
ax.axhline(base_bayes["W1"], color="#888888", ls=":", lw=1, label="Bayes trunk")
style(ax, "Final-sample W1 vs loop start t_s", "loop start t_s (larger = earlier)", "W1 to data")
ax.legend(fontsize=6.8, frameon=False)
ax = axs[1]
for i, mode in enumerate(["hard", "sample", "noisy"]):
    sub = df[df["mode"] == mode]
    ax.plot(sub.t_s, sub.mode_err, color=C[[0, 1, 3][i]], lw=2, label=f"{mode}: |P(major) − 0.7|")
    ax.plot(sub.t_s, sub.hybrid, color=C[[0, 1, 3][i]], lw=1.2, ls="--", label=f"{mode}: hybrid rate")
style(ax, "Mode-frequency error (solid) and hybrids (dashed)", "loop start t_s", "rate")
ax.legend(fontsize=6.5, frameon=False)
ax = axs[2]
ax.plot(rk.t, rk.R_none - rk.R_fed_hard, color=C[0], lw=2, label="R_none − R_fed (argmax twig)")
ax.plot(rk.t, rk.R_none - rk.R_fed_noisy, color=C[3], lw=2, label="R_none − R_fed (noisy twig)")
ax.plot(rk.t, rk.G, color="#888888", lw=1.2, ls="--", label="G = R_none − R_oracle")
ax.axhline(0, color="#999999", lw=0.8)
style(ax, "Per-step net value of feeding the twig (Thm S)", "t", "x0-MSE reduction")
ax.legend(fontsize=6.8, frameon=False)
ax = axs[3]
for i, m in enumerate(["hard", "sample", "noisy"]):
    col = C[[0, 1, 3][i]]
    ax.plot(bd.t_s, bd[f"bound_{m}"], color=col, lw=2, label=f"{m}: bound")
    ax.plot(bd.t_s, bd[f"KL_emp_{m}"], color=col, lw=1.2, ls="--", marker="o", ms=3, label=f"{m}: empirical KL")
style(ax, "Theorem K: KL bound vs empirical KL", "loop start t_s", "KL(x0_gen || p0)")
ax.set_yscale("log"); ax.set_ylim(5e-3, 5); ax.legend(fontsize=6.5, frameon=False, loc="lower left")
save(fig, "toy_c1_loop_start.png")

pd.set_option("display.width", 220)
print(df.round(4).to_string())
print(sm.to_string())
print(bd.round(4).to_string())
print(rk.iloc[::4].round(4).to_string())
print(g3.round(4).to_string())
