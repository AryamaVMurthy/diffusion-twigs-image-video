"""Toy (b): the optimal loop guidance scale w* vs a numerical sweep.

Prediction x0_w = v0 + w (v1 - v0): v0 = no-loop trunk, v1 = loop branch that reads a
fed stem. Theorem W: w* = E<x0 - v0, v1 - v0> / E||v1 - v0||^2, and in the
linear-Gaussian model with a branch trained on stems of extra noise eps_tr and fed
stems of extra noise eps_f:  w* = (s2 + eps_tr) / (s2 + eps_f),  s2 = Var(y_t | view).

Run: uv run python scripts/theory/toy_b_wstar.py   (~5 s)
"""
import numpy as np
import pandas as pd

from _common import C, GVec, OUT, coef, cond_cov, plt, save, stack, style

rng = np.random.default_rng(1)
k, d, t = 3, 16, 0.65
A = rng.standard_normal((d, k)) / np.sqrt(k)
u = rng.standard_normal(k); u /= np.linalg.norm(u)
SIG_N, SIG_C = 0.5, 0.5

g = GVec()
for name, n in [("z", k), ("n", d), ("eps", d), ("epsy", 1), ("eta", 1), ("xi", 1), ("ftr", 1), ("ff", 1)]:
    g.noise(name, n)
Z, Nn, E, Ey, Eta, Xi, Ftr, Ff = (g.basis(s) for s in ["z", "n", "eps", "epsy", "eta", "xi", "ftr", "ff"])
x0 = A @ Z + SIG_N * Nn
xt = (1 - t) * x0 + t * E
yt = (1 - t) * Z[:1] + t * Ey  # scalar stem: first layout factor, noisy state at t
text = u[None] @ Z + SIG_C * Eta
view = stack(xt, text)
s2 = float(cond_cov(yt, view)[0, 0])
N = 200000
WS = np.round(np.linspace(-0.5, 15.0, 1551), 3)
W = rng.standard_normal((g.D, N))


def run_case(name, fed, ytrain, view_=view, pred=None):
    """v0 = E[x0|view], v1 = E_lin[x0|view, y_train] applied to the fed stem."""
    K0 = coef(x0, view_)
    K1 = coef(x0, stack(view_, ytrain))
    V = view_ @ W
    v0 = K0 @ V
    v1 = K1 @ np.vstack([V, fed @ W])
    X = x0 @ W
    e0, dlt = X - v0, v1 - v0
    den = np.mean((dlt**2).sum(0))
    w_formula = np.mean((e0 * dlt).sum(0)) / den if den > 1e-12 else np.nan
    ws = WS
    a_, b_, c_ = np.mean((e0**2).sum(0)), np.mean((e0 * dlt).sum(0)), den
    curve = a_ - 2 * ws * b_ + ws**2 * c_  # exact MC MSE(w) on the grid (quadratic in w)
    return dict(case=name, w_pred=pred, w_projection=w_formula, w_sweep=ws[curve.argmin()],
                mse_w0=curve[np.argmin(np.abs(ws))], mse_w1=curve[np.argmin(np.abs(ws - 1))],
                mse_wstar=curve.min()), ws, curve


cases = []
curves = {}
# (i) oracle stem, branch trained on clean stems
r, ws, cv = run_case("oracle fed, trained clean", yt, yt, pred=1.0); cases.append(r); curves[r["case"]] = cv
# (ii) noisy fed stems, trained clean
for ef in [0.5, 2.0]:
    eps_f = ef * s2
    fed = yt + np.sqrt(eps_f) * Ff
    r, ws, cv = run_case(f"fed noise eps_f={ef}·s2, trained clean", fed, yt, pred=s2 / (s2 + eps_f))
    cases.append(r); curves[r["case"]] = cv
# (iii) branch trained on noisy stems (eps_tr = s2), fed oracle -> w* = 2
ytr = yt + np.sqrt(s2) * Ftr
r, ws, cv = run_case("oracle fed, trained with eps_tr=s2", yt, ytr, pred=2.0); cases.append(r); curves[r["case"]] = cv
# (iv) trained with eps_tr = eps_f (loop-aware training) -> w* = 1
r, ws, cv = run_case("fed eps_f=s2, trained eps_tr=s2 (loop-aware)", yt + np.sqrt(s2) * Ff, ytr, pred=1.0)
cases.append(r); curves[r["case"]] = cv
# (v) shuffled stem: an independent draw with the same marginal -> w* = 0
gsh = rng.standard_normal((g.D, N))
fed_sh_vals = (yt @ gsh)  # independent sample's stem
K0 = coef(x0, view); K1 = coef(x0, stack(view, yt))
V = view @ W; v0 = K0 @ V; v1 = K1 @ np.vstack([V, fed_sh_vals]); X = x0 @ W
e0, dlt = X - v0, v1 - v0
ws_ = WS
cv = np.array([np.mean(((e0 - w * dlt) ** 2).sum(0)) for w in ws_])
cases.append(dict(case="shuffled stem", w_pred=0.0, w_projection=np.mean((e0 * dlt).sum(0)) / np.mean((dlt**2).sum(0)),
                  w_sweep=ws_[cv.argmin()], mse_w0=cv[50], mse_w1=cv[150], mse_wstar=cv.min()))
curves["shuffled stem"] = cv
# (vi) routing for a pathway-limited trunk: trunk reads the caption through a noisy
#      pathway; a twig reading the clean caption feeds an estimate (a deterministic
#      re-encoding of information the system has: Bayes gain 0, Prop 3).
hview = stack(xt, text + 1.5 * Xi)
y0 = Z[:1]
for nm, target, trained in [
    ("routing: clean-stem branch (GT list), fed twig x0-estimate E[y0|x_t,text]", y0, y0),
    ("routing: noisy-state branch, fed twig estimate E[y_t|x_t,text]", yt, yt),
]:
    yhat = coef(target, view) @ view  # twig output, a function of (x_t, clean text)
    K0 = coef(x0, hview); K1 = coef(x0, stack(hview, trained))
    M0 = K0 @ hview; M1 = K1 @ stack(hview, yhat)
    e0M, dM = x0 - M0, M1 - M0
    wp = float(np.trace(e0M @ dM.T) / np.trace(dM @ dM.T))  # exact Gaussian projection
    r, ws, cv = run_case(nm, yhat, trained, view_=hview, pred=wp)
    cases.append(r); curves[r["case"]] = cv
yhat = coef(yt, view) @ view
# Bayes check for (vi): with the full view, feeding yhat changes nothing
K1b = coef(x0, stack(view, yt))
bayes_delta = K1b @ stack(view, yhat) - coef(x0, view) @ view
print("Bayes trunk + self-computed stem: max |v1 - v0| coefficient =", np.abs(bayes_delta).max().round(10))

df = pd.DataFrame(cases)
df.to_csv(f"{OUT}/toy_b_wstar.csv", index=False)
pd.set_option("display.width", 220)
print(f"s2 = Var(y_t | view) = {s2:.4f}")
print(df.round(4).to_string())

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for i, (name, cv) in enumerate(curves.items()):
    ws = WS
    rel = cv / cv[np.argmin(np.abs(ws - 0))]
    col = C[i] if i < 6 else ["#555555", "#999999"][i - 6]
    ax.plot(ws, rel, color=col, lw=2 if i < 6 else 1.4, ls="-" if i < 6 else "--", label=name)
    j = cv.argmin(); ax.plot(ws[j], rel[j], "o", color=col, ms=6, mec="white")
ax.axvline(0, color="#bbbbbb", lw=0.8); ax.axvline(1, color="#bbbbbb", lw=0.8)
ax.set_ylim(0.965, 1.05); ax.set_xlim(-0.5, 3.0)
style(ax, f"Loop guidance: MSE(w)/MSE(0) at t={t} (dots = sweep minima; one routing minimum is off-axis at w≈11.6)", "loop scale w", "relative x0-MSE")
ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
save(fig, "toy_b_wstar.png")
