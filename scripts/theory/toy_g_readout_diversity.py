"""Toy (g): argmax vs sampled twig reads and generative diversity (unconditional loop, R5-UNC / R5-UNC2).

x0 in R^2 is a mixture of K = 25 'scene types' (5 x 5 grid, spacing 3, sd 0.3) with Zipf weights, the stand-in for
'which class set / layout the image commits to'. The trunk is LIMITED: x0_hat = lam * Bayes + (1 - lam) * affine, so
alone it leaves 'unrecognisable' hybrids between scene types. At a single read time t_s the twig reads the scene
type from x_{t_s} and the trunk switches to the exact conditional pathway E[x0 | x_t, k] (routing a label through a
pathway the trunk reads well, as the class-list prompt does).

Reads: argmax of the posterior r(k | x_t) (mode-seeking), a posterior sample (calibrated), and a sample from an
over-confident posterior r^3 (a twig whose early reads are sharper than the truth).

Checks
  * TV(read-label law, pi) <= E_q[1 - max_k r_k] + TV(E_q r, pi)   (argmax distortion <= Bayes error at t_s)
  * Bayes error <= H(K | x_t) / 2 bits (Hellman-Raviv), H(K | x_t) non-decreasing in t
  * entropy / vocabulary / top-type share of the generated scene types vs t_s per read
  * MMD^2 (RBF, KID-like) and precision (1 - hybrid) / coverage (1 - TV of type law): mid-time argmax beats no loop,
    early argmax loses, sampled reads keep coverage at every t_s

Run: uv run python scripts/theory/toy_g_readout_diversity.py > docs/results/theory/toy_g_stdout.txt  (~50 s)
"""
import numpy as np
import pandas as pd

from _common import C, OUT, plt, save, style

rng = np.random.default_rng(7)
G = 5
K = G * G
MU = 3.0 * np.stack(np.meshgrid(np.arange(G) - (G - 1) / 2, np.arange(G) - (G - 1) / 2), -1).reshape(K, 2)
S0 = 0.3
w = 1 / np.arange(1, K + 1) ** 1.1
PI = (w / w.sum())[rng.permutation(K)]
M0 = PI @ MU
SIG = (PI[:, None, None] * (S0**2 * np.eye(2) + MU[:, :, None] * MU[:, None, :])).sum(0) - np.outer(M0, M0)
LAM = 0.6
N, NSTEP = 10000, 100
TS = 1 - np.arange(NSTEP + 1) / NSTEP
HYB = 2.5 * S0


def resp(x, t, pi=PI):
    v = (1 - t) ** 2 * S0**2 + t**2
    lp = np.log(pi)[None] - 0.5 * ((x[:, None, :] - (1 - t) * MU[None]) ** 2).sum(-1) / v
    lp -= lp.max(1, keepdims=True)
    r = np.exp(lp)
    return r / r.sum(1, keepdims=True)


def comp_hat(x, t, k):
    v = (1 - t) ** 2 * S0**2 + t**2
    return MU[k] + (1 - t) * S0**2 / v * (x - (1 - t) * MU[k])


def bayes_hat(x, t):
    v = (1 - t) ** 2 * S0**2 + t**2
    r = resp(x, t)
    comp = MU[None] + (1 - t) * S0**2 / v * (x[:, None, :] - (1 - t) * MU[None])
    return (r[:, :, None] * comp).sum(1)


def affine_hat(x, t):
    A = (1 - t) * SIG @ np.linalg.inv((1 - t) ** 2 * SIG + t**2 * np.eye(2))
    return M0 + (x - (1 - t) * M0) @ A.T


def trunk_hat(x, t):
    return LAM * bayes_hat(x, t) + (1 - LAM) * affine_hat(x, t)


def read(x, t, mode):
    r = resp(x, t)
    if mode == "argmax":
        return r.argmax(1)
    if mode == "sample_overconf":
        r = r**3; r /= r.sum(1, keepdims=True)
    u = rng.random(len(x))[:, None]
    return np.minimum((r.cumsum(1) < u).sum(1), K - 1)


def generate(t_s=None, mode=None, trunk="limited"):
    x = rng.standard_normal((N, 2))
    lab, info = None, {}
    for j in range(NSTEP):
        t, h = TS[j], TS[j] - TS[j + 1]
        if mode is not None and t <= t_s + 1e-9:
            if lab is None:
                r = resp(x, t)
                lab = read(x, t, mode)
                pi_read = np.bincount(lab, minlength=K) / N
                info = dict(tv_read=0.5 * np.abs(pi_read - PI).sum(), bayes_err_q=float(np.mean(1 - r.max(1))),
                            tv_Eq_r=0.5 * np.abs(r.mean(0) - PI).sum())
            x0h = comp_hat(x, t, lab)
        else:
            x0h = bayes_hat(x, t) if trunk == "bayes" else trunk_hat(x, t)
        x = x - h * (x - x0h) / t
    return x, info


def nearest(x):
    d = np.sqrt(((x[:, None, :] - MU[None]) ** 2).sum(-1))
    return d.argmin(1), d.min(1)


def true_samples(n):
    k = rng.choice(K, n, p=PI)
    return MU[k] + S0 * rng.standard_normal((n, 2))


REF = true_samples(N)


def mmd2(a, b, bw=1.5, m=1500, reps=3):
    """Unbiased MMD^2 with an RBF kernel, averaged over random subsets (KID-like)."""
    out = []
    for _ in range(reps):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        k = lambda u, v: np.exp(-((u[:, None, :] - v[None]) ** 2).sum(-1) / (2 * bw**2))
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        np.fill_diagonal(kxx, 0); np.fill_diagonal(kyy, 0)
        out.append(kxx.sum() / (m * (m - 1)) + kyy.sum() / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(out))


def metrics(x):
    k, d = nearest(x)
    ok = d <= HYB
    q = np.bincount(k[ok], minlength=K) / N                  # P(recognisable and type k)
    lab = q / max(q.sum(), 1e-12)
    H = -np.sum(lab[lab > 0] * np.log2(lab[lab > 0]))
    return dict(hybrid=float(1 - ok.mean()), type_entropy_bits=float(H),
                vocab150=float(np.sum(1 - (1 - q) ** 150)), top_type_share=float(lab.max()),
                coverage=float(1 - 0.5 * np.abs(lab - PI).sum()), mmd2_x100=100 * mmd2(x, REF))


H_PI = float(-np.sum(PI * np.log2(PI)))
rows = []
for name, kw in [("data", None), ("no loop (limited trunk)", dict()), ("Bayes trunk", dict(trunk="bayes"))]:
    x = REF if kw is None else generate(**kw)[0]
    rows.append(dict(read=name, t_s=np.nan, **metrics(x)))
for mode in ("argmax", "sample", "sample_overconf"):
    for t_s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        x, info = generate(t_s, mode)
        rows.append(dict(read=mode, t_s=t_s, **metrics(x), **info))
df = pd.DataFrame(rows)
df["tv_bound"] = df.bayes_err_q + df.tv_Eq_r

# posterior entropy and Bayes error along the forward process (exact data marginal p_t)
pe = []
x0 = true_samples(N)
eps = rng.standard_normal((N, 2))
for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    r = resp((1 - t) * x0 + t * eps, t)
    Hc = float(np.mean(-(r * np.log2(np.maximum(r, 1e-300))).sum(1)))
    pe.append(dict(t=t, posterior_entropy_bits=Hc, bayes_error=float(np.mean(1 - r.max(1))),
                   hellman_raviv_bound=Hc / 2, mutual_info_bits=H_PI - Hc))
pedf = pd.DataFrame(pe)

df.to_csv(f"{OUT}/toy_g_readouts.csv", index=False)
pedf.to_csv(f"{OUT}/toy_g_posterior_entropy.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
labels = {"argmax": "argmax read", "sample": "sampled read", "sample_overconf": "sampled, over-confident twig"}
base = df.set_index("read")
for i, mode in enumerate(labels):
    s = df[df.read == mode]
    axs[0].plot(s.t_s, s.vocab150, color=C[i], lw=2, marker="o", ms=4, label=labels[mode])
    axs[1].plot(s.t_s, s.mmd2_x100, color=C[i], lw=2, marker="o", ms=4, label=labels[mode])
    axs[2].plot(1 - s.hybrid, s.coverage, color=C[i], lw=2, marker="o", ms=4, label=labels[mode])
for ax, col in ((axs[0], "vocab150"), (axs[1], "mmd2_x100")):
    ax.axhline(base.loc["no loop (limited trunk)", col], color="#888888", ls="--", lw=1, label="no loop")
    ax.axhline(base.loc["data", col], color=C[5], ls=":", lw=1, label="data")
axs[2].plot(1 - base.loc["no loop (limited trunk)", "hybrid"], base.loc["no loop (limited trunk)", "coverage"], "s",
            color="#888888", ms=7, label="no loop")
style(axs[0], "Diversity: distinct scene types in 150 samples", "read time t_s (larger = earlier)", "vocabulary@150")
style(axs[1], "KID-like distance to data", "read time t_s (larger = earlier)", "MMD² × 100")
style(axs[2], "Precision vs coverage (points: t_s)", "precision = 1 − hybrid rate", "coverage = 1 − TV(type law, π)")
for ax in axs:
    ax.legend(fontsize=6.5, frameon=False)
save(fig, "toy_g_readout_diversity.png")

pd.set_option("display.width", 240)
print(f"H(pi) = {H_PI:.3f} bits, K = {K}, lam = {LAM}")
print(df.round(4).to_string(), "\n")
print(pedf.round(4).to_string())
