"""Toy (h): the video two-pass restart as one step of a noisy Gibbs / fixed-point iteration on (x, m):
x ~ p_editor(x | m, c), m = T(x_tr, c).

Same editor as toy (d), with one change that matters for timing: x = target position of the moved object (source at 0),
observed by the trunk through D object dimensions, so the position statistic follows x_t = (1-t) x0 + (t / sqrt(D)) eps
(the object's many latent pixels pin its position long before t = 0; D = 1 is toy (d)). Editor prior
pi_s N(0, s_s^2) + (1-pi_s) N(0, s_m^2) (the 'stay' component comes from video pretraining), the change
condition c = x* + N(0, s_c^2) is read through a tempered pathway (beta < 1), and a supplied mask m is an extra
likelihood N(m; x, s_o^2). Data edits always move (|x*| > 0.5). Masks are intervals of width WID, so
'mask IoU' is literal: IoU(a, b) = (WID - |a-b|) / (WID + |a-b|) for |a-b| < WID.

Twig T: trained on DATA forward states, so it is the data-law posterior p_data(x* | x_t, c) read at time t_r
(x_t carries the same information as the editor's x0_hat). Reads: posterior mean, MAP, posterior sample.
In pass 1 it is evaluated on the EDITOR's own states, which is where it differs from its validation numbers.
'c-blind' twig = no access to the change condition except through x_t (our text subset: the twig has no text input);
'x-blind' twig = reads only c (a pure layout-from-condition predictor).

Experiments
  h0  commitment speed D: inner-loop oracle at t <= .82/.70 vs restart oracle (why the V-D loop was inert).
  h1  inner loop (old V-D): mask supplied only from t <= .82/.70 (steps 10/14 of 25 under Wan's flow shift 3)
      or t <= .6/.44, twig vs oracle.
  h2  outer loop (V-R): pass 1 normal, twig read at t_r, pass 2 from the SAME noise with the mask from step 0.
      Read time t_r x read type; shift, source-mask ('stay') and oracle controls; c-blind and x-blind twigs.
  h3  iterated outer loop k = 1..4 vs the homogeneous 2-state (stay/move) Markov prediction
      s_k = s* + (1-a-b)^k (s_0 - s*).

Run: uv run python scripts/theory/toy_h_video_outer_loop.py > docs/results/theory/toy_h_stdout.txt  (~35 s)
"""
import numpy as np
import pandas as pd

from _common import C, OUT, plt, save, style

rng = np.random.default_rng(5)
PI_S, S_S, S_M, S_C, S_O, BETA = 0.4, 0.1, 1.5, 0.7, 0.3, 0.4
D = 256          # effective object dimensions carrying the position (commitment speed); D = 1 is toy (d)
WID, R_COPY = 2.0, 0.3
N, NSTEP = 16000, 100
TS = 1 - np.arange(NSTEP + 1) / NSTEP
GRID = np.linspace(-7, 7, 1401)
LOGPRIOR = np.where(np.abs(GRID) > 0.5, -0.5 * GRID**2 / S_M**2, -np.inf)


def data(n):
    x = np.empty(0)
    while len(x) < n:
        z = S_M * rng.standard_normal(2 * n)
        x = np.r_[x, z[np.abs(z) > 0.5]]
    x = x[:n]
    return x, x + S_C * rng.standard_normal(n)


def iou(a, b):
    d = np.abs(a - b)
    return np.where(d < WID, (WID - d) / (WID + d), 0.0)


def posterior(c, prec_c, xm=None, prec_m=0.0):
    """Editor posterior mixture params (N,2) given tempered c and an optional supplied mask centred at xm."""
    P = prec_c + prec_m
    m_l = (prec_c * c + (prec_m * xm if prec_m > 0 else 0.0)) / P
    tau2 = 1.0 / P
    sk2 = np.array([S_S**2, S_M**2])
    logw = np.log([PI_S, 1 - PI_S]) - 0.5 * m_l[:, None] ** 2 / (sk2 + tau2) - 0.5 * np.log(sk2 + tau2)
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    mk = sk2 / (sk2 + tau2) * m_l[:, None]
    sd = np.sqrt(sk2 * tau2 / (sk2 + tau2)) * np.ones_like(mk)
    return w, mk, sd


def x0hat(x, t, w, mk, sd):
    """E[x0 | x_t] for a per-sample 2-component posterior mixture, position noise t / sqrt(D)."""
    v = (1 - t) ** 2 * sd**2 + t**2 / D
    lp = np.log(np.maximum(w, 1e-300)) - 0.5 * (x[:, None] - (1 - t) * mk) ** 2 / v - 0.5 * np.log(v)
    r = np.exp(lp - lp.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return (r * (mk + (1 - t) * sd**2 / v * (x[:, None] - (1 - t) * mk))).sum(1)


def run(z, prm, switches=(), record=()):
    """PF-ODE from noise z. switches: list of (t_switch, fn(x_t, t) -> params) applied once t <= t_switch.
    record: times at which x_t is stored. Returns x0, {t: x_t}."""
    x, cur, rec, sw = z.copy(), prm, {}, list(switches)
    for j in range(NSTEP):
        t, h = TS[j], TS[j] - TS[j + 1]
        for tr in record:
            if abs(t - tr) < 1e-9:
                rec[tr] = x.copy()
        while sw and t <= sw[0][0] + 1e-9:
            cur = sw.pop(0)[1](x, t)
        w, mk, sd = cur
        x = x - h * (x - x0hat(x, t, w, mk, sd)) / t
    return x, rec


def twig(xt, t, c, read="mean", use_x=True, use_c=True):
    """Data-law posterior of the target position given (x_t, c) on a grid; read = mean / map / sample."""
    out = np.empty(len(c))
    for s in range(0, len(c), 2000):
        sl = slice(s, s + 2000)
        lp = np.broadcast_to(LOGPRIOR, (len(c[sl]), len(GRID))).copy()
        if use_x:
            lp += -0.5 * (xt[sl, None] - (1 - t) * GRID[None]) ** 2 * D / t**2
        if use_c:
            lp += -0.5 * (c[sl, None] - GRID[None]) ** 2 / S_C**2
        p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        if read == "mean":
            out[sl] = p @ GRID
        elif read == "map":
            out[sl] = GRID[p.argmax(1)]
        else:
            u = rng.random(len(p))[:, None]
            out[sl] = GRID[np.minimum((p.cumsum(1) < u).sum(1), len(GRID) - 1)]
    return out


xs, c = data(N)
eps = rng.standard_normal(N)
PRE = posterior(c, BETA / S_C**2)
def with_mask(m): return posterior(c, BETA / S_C**2, m, 1 / S_O**2)


def summ(x, name, **kw):
    return dict(setting=name, **kw, mask_iou=float(iou(x, xs).mean()), stay_rate=float(np.mean(np.abs(x) < R_COPY)),
                rmse=float(np.sqrt(np.mean((x - xs) ** 2))))


# ---------------------------------------------------------------- h0: commitment speed
sweep = []
for dd in (1, 4, 16, 64, 256, 1024):
    D = dd
    z = eps / np.sqrt(D)
    p1 = float(iou(run(z, PRE)[0], xs).mean())
    late = float(iou(run(z, PRE, switches=[(0.82, lambda x_, t_: with_mask(xs))])[0], xs).mean())
    rs = float(iou(run(z, with_mask(xs))[0], xs).mean())
    sweep.append(dict(D=dd, pass1_iou=p1, late_oracle_gain=late - p1, restart_oracle_gain=rs - p1,
                      late_share_of_restart=(late - p1) / (rs - p1)))
sweepdf = pd.DataFrame(sweep)
D = 256
z = eps / np.sqrt(D)

rows = []
# ---------------------------------------------------------------- baselines
TR = (0.1, 0.2, 0.3, 0.43, 0.5, 0.7, 0.9)        # 0.43 = step 20 of 25 under flow shift 3 (the V-R read)
x1, rec1 = run(z, PRE, record=TR)
rows.append(summ(x1, f"pass 1 (no mask, beta={BETA})"))
xb, _ = run(z, posterior(c, 1 / S_C**2))
rows.append(summ(xb, "Bayes editor (beta=1), no mask"))
xo, _ = run(z, with_mask(xs))
rows.append(summ(xo, "oracle mask from step 0 (= oracle restart)"))
xsrc, _ = run(z, with_mask(0 * xs))
rows.append(summ(xsrc, "source ('stay') mask from step 0"))
rows.append(dict(setting="copy source (x=0)", mask_iou=float(iou(0 * xs, xs).mean()), stay_rate=1.0))

# ---------------------------------------------------------------- h1: inner late loop (V-D)
for lab, pts in [("inner loop t<=.82,.70 (steps 10,14/25, shift 3)", (0.82, 0.70)), ("inner loop t<=.6,.44", (0.6, 0.44)),
                 ("inner loop t<=.95,.90 (steps 2,4/25, shift 3)", (0.95, 0.90))]:
    for kind in ["twig mean", "oracle"]:
        fn = (lambda x_, t_: with_mask(xs)) if kind == "oracle" else (lambda x_, t_: with_mask(twig(x_, t_, c)))
        xl, _ = run(z, PRE, switches=[(p, fn) for p in pts])
        rows.append(summ(xl, f"{lab}: {kind}"))
df = pd.DataFrame(rows)

# ---------------------------------------------------------------- twig accuracy: validation (data states) vs rollout
acc = []
stay1 = np.abs(x1) < R_COPY
for tr in TR:
    xt_val = (1 - tr) * xs + tr * rng.standard_normal(N) / np.sqrt(D)
    m_roll = twig(rec1[tr], tr, c)
    acc.append(dict(t_r=tr, twig_iou_val=float(iou(twig(xt_val, tr, c), xs).mean()),
                    twig_iou_rollout=float(iou(m_roll, xs).mean()),
                    twig_iou_rollout_pass1_stay=float(iou(m_roll, xs)[stay1].mean()),
                    twig_iou_with_pass1_output=float(iou(m_roll, x1).mean()),
                    pass1_iou=float(iou(x1, xs).mean()), stay_baseline_iou=float(iou(0 * xs, xs).mean())))
accdf = pd.DataFrame(acc)

# ---------------------------------------------------------------- h2: outer loop, read time x read type, controls
outer = []
for tr in TR:
    for read in ("mean", "map", "sample"):
        m = twig(rec1[tr], tr, c, read)
        x2, _ = run(z, with_mask(m))
        outer.append(summ(x2, "restart", t_r=tr, read=read, twig_iou=float(iou(m, xs).mean())))
    for lab, kw in [("restart c-blind twig", dict(use_c=False)), ("restart x-blind twig (c only)", dict(use_x=False))]:
        m = twig(rec1[tr], tr, c, "mean", **kw)
        x2, _ = run(z, with_mask(m))
        outer.append(summ(x2, lab, t_r=tr, read="mean", twig_iou=float(iou(m, xs).mean())))
m = twig(rec1[0.43], 0.43, c) + 1.5 * WID * np.sign(rng.standard_normal(N))
x2, _ = run(z, with_mask(m))
outer.append(summ(x2, "restart shifted twig (+-1.5 W)", t_r=0.43, read="mean", twig_iou=float(iou(m, xs).mean())))
outdf = pd.DataFrame(outer)
outdf["gain_vs_pass1"] = outdf.mask_iou - float(iou(x1, xs).mean())
outdf["follow_ratio"] = outdf.mask_iou / outdf.twig_iou

# ---------------------------------------------------------------- h3: iterated outer loop + 2-state Markov prediction
it = []
for tr, read, kw in [(0.43, "mean", {}), (0.9, "mean", {}), (0.43, "sample", {}), (0.43, "mean", dict(use_c=False))]:
    lab = f"t_r={tr}, {read}" + (", c-blind" if kw else "")
    xk, reck = x1, rec1
    stays, ious = [np.abs(x1) < R_COPY], [float(iou(x1, xs).mean())]
    for k in range(1, 5):
        m = twig(reck[tr], tr, c, read, **kw)
        xk, reck = run(z, with_mask(m), record=(tr,))
        stays.append(np.abs(xk) < R_COPY); ious.append(float(iou(xk, xs).mean()))
    s0, st1 = stays[0], stays[1]
    a = float(np.mean(~st1[s0]))      # stay -> move
    b = float(np.mean(st1[~s0]))      # move -> stay
    sstar = b / (a + b) if a + b > 0 else np.nan
    for k in range(5):
        it.append(dict(chain=lab, k=k, stay_sim=float(stays[k].mean()),
                       stay_2state=float(sstar + (1 - a - b) ** k * (s0.mean() - sstar)),
                       mask_iou=ious[k], a=a, b=b, s_star=sstar, contraction=1 - a - b))
itdf = pd.DataFrame(it)

sweepdf.to_csv(f"{OUT}/toy_h_commitment_D.csv", index=False)
df.to_csv(f"{OUT}/toy_h_settings.csv", index=False)
accdf.to_csv(f"{OUT}/toy_h_twig_accuracy.csv", index=False)
outdf.to_csv(f"{OUT}/toy_h_restart.csv", index=False)
itdf.to_csv(f"{OUT}/toy_h_iterations.csv", index=False)

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
ax = axs[0]
ax.plot(accdf.t_r, accdf.twig_iou_val, color=C[0], lw=2, marker="o", ms=4, label="twig IoU on data states (val)")
ax.plot(accdf.t_r, accdf.twig_iou_rollout, color=C[1], lw=2, marker="o", ms=4, label="twig IoU on pass-1 states")
ax.plot(accdf.t_r, accdf.twig_iou_with_pass1_output, color=C[2], lw=2, marker="o", ms=4, label="twig IoU with pass-1 output (echo)")
ax.axhline(accdf.pass1_iou.iloc[0], color="#888888", ls="--", lw=1, label="pass-1 output IoU")
style(ax, "Twig: validation vs own rollouts", "read time t_r (larger = earlier)", "IoU")
ax.legend(fontsize=7, frameon=False)
ax = axs[1]
base = df.set_index("setting").mask_iou
for i, read in enumerate(["mean", "map", "sample"]):
    s = outdf[(outdf.setting == "restart") & (outdf.read == read)]
    ax.plot(s.t_r, s.mask_iou, color=C[i], lw=2, marker="o", ms=4, label=f"restart, twig {read}")
s = outdf[outdf.setting.str.contains("c-blind")]
ax.plot(s.t_r, s.mask_iou, color=C[3], lw=1.5, ls=":", marker="s", ms=3, label="restart, c-blind twig")
ax.axhline(base.iloc[0], color="#888888", ls="--", lw=1, label="pass 1")
ax.axhline(base.iloc[2], color=C[4], ls="--", lw=1, label="oracle restart")
ax.axhline(base.iloc[5 + 1], color=C[5], ls="-.", lw=1, label="oracle, inner loop steps 10/14")
style(ax, "One outer step vs read time", "twig read time t_r in pass 1", "mask IoU")
ax.legend(fontsize=6.5, frameon=False)
ax = axs[2]
for i, (lab, g) in enumerate(itdf.groupby("chain", sort=False)):
    ax.plot(g.k, g.mask_iou, color=C[i], lw=2, marker="o", ms=4, label=lab)
style(ax, "Iterated outer loop", "outer iteration k (0 = pass 1)", "mask IoU")
ax.legend(fontsize=6.5, frameon=False)
save(fig, "toy_h_video_outer_loop.png")

pd.set_option("display.width", 220)
for d in (sweepdf, df, accdf, outdf, itdf):
    print(d.round(4).to_string(), "\n")
