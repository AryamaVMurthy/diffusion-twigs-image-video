"""Toy (e): asymmetric trunk/stem schedules.

e1  Closed-form Bayes Delta(t_x, t_y) in the toy-(a) model (text supplied): monotone
    decreasing in t_y (cleaner stem = more value), increasing in t_x at fixed t_y;
    curves along t_y = t_x^gamma (gamma > 1: stem ahead).
e2  Joint generation with exact vs limited networks along schedules t_y = tau^gamma,
    t_x = tau. Scalar (x0, y0), corr rho. Exact networks: any schedule is exact.
    Limited trunk (cannot read the stem) / limited stem (cannot read the trunk) /
    both reading the other through a noisy pathway. Everything is linear, so the final
    joint covariance is propagated exactly (no Monte Carlo).

Run: uv run python scripts/theory/toy_e_asym_schedule.py   (~20 s)
"""
import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

from _common import C, GVec, OUT, mse, plt, save, stack, style

# ---------------------------------------------------------------- e1
rng = np.random.default_rng(0)
k, d = 4, 16
A = rng.standard_normal((d, k)) / np.sqrt(k)
u = rng.standard_normal(k); u /= np.linalg.norm(u)
g = GVec()
for name, n in [("z", k), ("n", d), ("eps", d), ("epsy", k), ("eta", 1)]:
    g.noise(name, n)
Z, Nn, E, Ey, Eta = (g.basis(s) for s in ["z", "n", "eps", "epsy", "eta"])
x0 = A @ Z + 0.5 * Nn
text = u[None] @ Z + 0.5 * Eta


def delta(tx, ty):
    xt = (1 - tx) * x0 + tx * E
    yt = (1 - ty) * Z + ty * Ey
    return mse(x0, stack(xt, text)) - mse(x0, stack(xt, yt, text))


grid = np.round(np.linspace(0.02, 0.98, 49), 3)
H = np.array([[delta(tx, ty) for tx in grid] for ty in grid])  # rows: t_y
pd.DataFrame(H, index=grid, columns=grid).to_csv(f"{OUT}/toy_e1_delta_tx_ty.csv")
mono_ty = bool(np.all(np.diff(H, axis=0) <= 1e-10))
mono_tx = bool(np.all(np.diff(H, axis=1) >= -1e-10))
curves = []
for gam in [0.5, 1.0, 2.0, 4.0]:
    vals = [delta(tx, tx**gam) for tx in grid]
    curves.append(dict(gamma=gam, t_peak=float(grid[int(np.argmax(vals))]), max_delta=float(max(vals)),
                       delta_at_0p9=float(vals[int(np.argmin(np.abs(grid - 0.9)))])))
cdf = pd.DataFrame(curves)
cdf.to_csv(f"{OUT}/toy_e1_gamma_curves.csv", index=False)

# ---------------------------------------------------------------- e2
RHO = 0.8
L = np.linalg.cholesky(np.array([[1, RHO], [RHO, 1]]))


def fwd_coefs(tx, ty, sig_a, sig_b, trunk_reads, stem_reads):
    """Bayes-linear coefficients of each network on its view, under the forward process.
    Base for training data: (g1, g2, ex, ey, xa, xb)."""
    B = np.zeros((6, 6)); B[:2, :2] = L.T  # not used directly
    X0 = np.r_[L[0], 0, 0, 0, 0]; Y0 = np.r_[L[1], 0, 0, 0, 0]
    Xt = (1 - tx) * X0 + tx * np.eye(6)[2]
    Yt = (1 - ty) * Y0 + ty * np.eye(6)[3]
    Ya = Yt + sig_a * np.eye(6)[4]
    Xb = Xt + sig_b * np.eye(6)[5]

    def K(target, obs):
        O = np.array(obs)
        return target @ O.T @ np.linalg.pinv(O @ O.T)

    kx = K(X0, [Xt, Ya] if trunk_reads else [Xt])
    ky = K(Y0, [Yt, Xb] if stem_reads else [Yt])
    return kx, ky


def run(gamma, sig_a=0.0, sig_b=0.0, trunk_reads=True, stem_reads=True, n=2000):
    # grid fine in BOTH t_x = tau and t_y = tau^gamma (union of the two preimage grids)
    lin = np.linspace(1, 0, n + 1)
    taus = np.unique(np.r_[lin, lin ** (1 / gamma)])[::-1]
    n = len(taus) - 1
    # sampler base (ex, ey, xa, xb): state x, y as linear maps
    Mx = np.array([1.0, 0, 0, 0]); My = np.array([0, 1.0, 0, 0])
    Xa = np.array([0, 0, 1.0, 0]); Xb_ = np.array([0, 0, 0, 1.0])
    for j in range(n):
        tau, tau2 = taus[j], taus[j + 1]
        tx, ty = tau, tau**gamma
        tx2, ty2 = tau2, tau2**gamma
        kx, ky = fwd_coefs(tx, ty, sig_a, sig_b, trunk_reads, stem_reads)
        vx = [Mx, My + sig_a * Xa] if trunk_reads else [Mx]
        vy = [My, Mx + sig_b * Xb_] if stem_reads else [My]
        x0h = sum(c * v for c, v in zip(kx, vx))
        y0h = sum(c * v for c, v in zip(ky, vy))
        Mx = Mx - (tx - tx2) * (Mx - x0h) / tx
        My = My - (ty - ty2) * (My - y0h) / ty if ty > 1e-12 else My
    M = np.vstack([Mx, My])
    S = M @ M.T
    T = np.array([[1, RHO], [RHO, 1]])
    rS = np.real(sqrtm(S))
    w2 = float(np.sqrt(max(np.trace(S) + np.trace(T) - 2 * np.trace(np.real(sqrtm(rS @ T @ rS))), 0)))
    return dict(var_x=S[0, 0], var_y=S[1, 1], corr=S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]), W2=w2)


gammas = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
settings = {
    "exact networks": dict(),
    "trunk cannot read stem": dict(trunk_reads=False),
    "stem cannot read trunk": dict(stem_reads=False),
    "both read through noisy pathway (σ=1)": dict(sig_a=1.0, sig_b=1.0),
    "trunk pathway σ=2, stem pathway σ=0.5": dict(sig_a=2.0, sig_b=0.5),
}
rows = []
for name, kw in settings.items():
    for gm in gammas:
        rows.append(dict(setting=name, gamma=gm, **run(gm, **kw)))
e2 = pd.DataFrame(rows)
e2.to_csv(f"{OUT}/toy_e2_joint_schedules.csv", index=False)

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
ax = axs[0]
im = ax.imshow(H, origin="lower", extent=[grid[0], grid[-1], grid[0], grid[-1]], cmap="Blues", aspect="auto")
ax.plot(grid, grid, color="#f47230", lw=1.5, label="synchronous t_y = t_x")
ax.plot(grid, grid**2, color="#00b894", lw=1.5, label="stem ahead t_y = t_x²")
fig.colorbar(im, ax=ax, fraction=0.046)
style(ax, "Bayes Δ(t_x, t_y)", "trunk noise t_x", "stem noise t_y")
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax = axs[1]
for i, gam in enumerate([0.5, 1.0, 2.0, 4.0]):
    ax.plot(grid, [delta(tx, tx**gam) for tx in grid], color=C[i], lw=2, label=f"t_y = t_x^{gam}")
style(ax, "Δ along schedules (γ>1: stem ahead)", "trunk noise t_x", "Δ")
ax.legend(fontsize=7, frameon=False)
ax = axs[2]
for i, name in enumerate(settings):
    sub = e2[e2.setting == name]
    ax.plot(sub.gamma, sub.W2, color=C[i], lw=2, marker="o", ms=4, label=name)
ax.set_xscale("log", base=2)
style(ax, "Joint-sample error vs schedule offset", "γ  (t_y = t_x^γ; >1 stem ahead)", "W2 to true joint")
ax.legend(fontsize=6.8, frameon=False)
save(fig, "toy_e_asym_schedule.png")

pd.set_option("display.width", 200)
print("Delta monotone decreasing in t_y:", mono_ty, "| increasing in t_x at fixed t_y:", mono_tx)
print(cdf.round(4).to_string())
print(e2.round(4).to_string())
