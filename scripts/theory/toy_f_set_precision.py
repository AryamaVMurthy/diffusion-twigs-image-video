"""Toy (f): class-list prompts as conditioning on a set S; gain vs list precision / recall (R5-DEP, R5_prec).

Scenes: V = 133 classes with Zipf presence rates (mean |Y| = 6), Gamma areas. Two twigs read the scene at the three
loop points (steps 6/10/14 of 20; with Sana's flow shift 3 these are t = .875/.75/.56):
  seg twig       area-weighted evidence d_k * sqrt(rel. area), threshold theta_k; calibrated so that precision is
                 .64/.67/.72 and recall .45 at the three reads (R5-THEORY: .63 at t=.9 -> .81 at t=.2, recall ~.45,
                 interpolated linearly in t)
  presence twig  area-free evidence, reported probability q~ = sigmoid(logit pi + d s - d^2/2 + bias): calibrated
                 (bias) so that thr .5 gives precision = recall = .41 at the middle read (R5-DEP val numbers)
Noise is shared across reads (persistence GAM) and across the two stems (correlation RHO: both read trunk features).
Loop echo: a wrongly listed class is drawn by the trunk with prob ECHO and then looks present to later reads.

Gain models (docs/twigs_theory_r5b.md, Section F)
  KL      closed-world product model: KL(p(.|S) || p(.|Y)) = k+ |S\\Y| + k- |Y\\S|; gain = 1 - KL(S)/KL(no list)
  CLIP    linear: CLIP(S) = 2.15 (1 - kN * missed-area - kP * FP/|Y|), (kN, kP) fitted to seg-union (+.42) and
          shuffled (-.15); held-out check: presence sampled read (+.46)
  halluc  dH(S) = dH(oracle) + h * FP/|Y|, h fitted to seg-union (-.019) with dH(oracle) = -.146

Run: uv run python scripts/theory/toy_f_set_precision.py > docs/results/theory/toy_f_stdout.txt  (~40 s)
"""
import numpy as np
import pandas as pd

from _common import C, OUT, plt, save, style

rng = np.random.default_rng(11)
V, NI, NY, CAP = 133, 12000, 6.0, 12
GAM, RHO, ECHO = 0.6, 0.3, 0.5
SEG_P = [0.64, 0.67, 0.72]     # at t = .875/.75/.56 (steps 6/10/14 of 20, flow shift 3)
SEG_R = 0.45
PRES_PR = 0.41
OBS = dict(oracle=2.15, seg_union=0.42, shuffled=-0.15, pres_sample_union=0.46)   # CLIP deltas, depth-only
H_OR, H_SEG = -0.146, -0.019                                                       # hallucination deltas

rank = np.arange(1, V + 1)
lo, hi = 0.01, 10.0
for _ in range(60):
    s = (lo + hi) / 2
    lo, hi = (s, hi) if np.minimum(0.9, s / rank**0.8).sum() < NY else (lo, s)
PI_C = np.minimum(0.9, s / rank**0.8)
Y = rng.random((NI, V)) < PI_C
Y[Y.sum(1) == 0, 0] = True
AREA = rng.gamma(0.7, size=(NI, V)) * Y
AREA /= AREA.sum(1, keepdims=True)
NYI = Y.sum(1)
REL = AREA * NYI[:, None]                                  # 1 = an average-sized class of that image
LOGIT_PI = np.log(PI_C / (1 - PI_C))

XI0, XIS, XIP = (rng.standard_normal((NI, V)) for _ in range(3))
ETA_S, ETA_P = rng.standard_normal((3, NI, V)), rng.standard_normal((3, NI, V))
ECHO_U = rng.random((3, NI, V))


def noise(k, stem, rho=RHO):
    own, eta = (XIS, ETA_S) if stem == "seg" else (XIP, ETA_P)
    return np.sqrt(rho) * XI0 + np.sqrt(GAM - rho) * own + np.sqrt(1 - GAM) * eta[k]


def cap_by(score, on):
    """Keep at most CAP selected entries per row, highest score first."""
    if (on.sum(1) <= CAP).all():
        return on
    s = np.where(on, score, -np.inf)
    kth = -np.sort(-s, 1)[:, CAP - 1:CAP]
    return on & (s >= kth)


def pr(S, Yv=Y):
    tp = (S & Yv).sum()
    return tp / max(S.sum(), 1), tp / Yv.sum()


# ---------------------------------------------------------------- calibration (no loop, forward states)
CAL = slice(0, 4000)


def seg_score(k, d, rel=REL, rho=RHO):
    return d * np.sqrt(rel) + noise(k, "seg", rho)


SEG_D, SEG_TH = [], []
for k in range(3):
    best = None
    for d in np.linspace(0.5, 6, 45):
        sc = seg_score(k, d)[CAL]
        lo_, hi_ = -3.0, 10.0
        for _ in range(30):
            th = (lo_ + hi_) / 2
            r = ((sc > th) & Y[CAL]).sum() / Y[CAL].sum()
            lo_, hi_ = (th, hi_) if r > SEG_R else (lo_, th)
        p, r = pr(sc > th, Y[CAL])
        if best is None or abs(p - SEG_P[k]) < best[0]:
            best = (abs(p - SEG_P[k]), d, th)
    SEG_D.append(best[1]); SEG_TH.append(best[2])


def pres_q(k, d, bias, y_eff=Y, rho=RHO, calibrated=False):
    s = d * y_eff + noise(k, "pres", rho)
    return 1 / (1 + np.exp(-(LOGIT_PI + d * s - d**2 / 2 + (0 if calibrated else bias))))


best = None
for d in np.linspace(0.5, 4, 36):
    lo_, hi_ = -2.0, 12.0
    for _ in range(30):
        b = (lo_ + hi_) / 2
        r = ((pres_q(1, d, b)[CAL] > 0.5) & Y[CAL]).sum() / Y[CAL].sum()
        lo_, hi_ = (lo_, b) if r > PRES_PR else (b, hi_)
    p, r = pr(pres_q(1, d, b)[CAL] > 0.5, Y[CAL])
    if best is None or abs(p - PRES_PR) < best[0]:
        best = (abs(p - PRES_PR), d, b)
PRES_D_MID, PRES_BIAS = best[1], best[2]
PRES_D = [PRES_D_MID * SEG_D[k] / SEG_D[1] for k in range(3)]

# ---------------------------------------------------------------- loop simulation
def run(strategy, accum="union", k_top=3, thr=0.5, rho=RHO, qstar=None, echo=ECHO):
    lst = np.zeros((NI, V), bool)
    drawn = np.zeros((NI, V), bool)                    # wrongly listed classes the trunk has drawn (echo)
    for k in range(3):
        y_eff = Y | drawn
        rel = np.where(drawn & ~Y, 1.0, REL)
        seg_sc = seg_score(k, SEG_D[k], rel, rho)
        seg_on = cap_by(seg_sc, seg_sc > SEG_TH[k])
        q = pres_q(k, PRES_D[k], PRES_BIAS, y_eff, rho, calibrated=qstar is not None)
        if strategy == "seg":
            new = seg_on
        elif strategy == "pres_thr":
            new = cap_by(q, q > thr)
        elif strategy == "pres_sample":
            new = cap_by(q, rng.random((NI, V)) < q)
        elif strategy == "topk":
            kth = -np.sort(-q, 1)[:, k_top - 1:k_top]
            new = (q >= kth) & (q > thr)
        elif strategy == "agree":
            new = seg_on & (q > thr)
        elif strategy == "bayes":
            new = cap_by(q, q > qstar)
        new = new.copy()
        lst = cap_by(np.where(lst, 10.0, 0.0) + q, lst | new) if accum == "union" else new
        drawn |= lst & ~Y & (ECHO_U[k] < echo)
    return lst


def kl_bern(a, b):
    a = np.clip(a, 1e-9, 1 - 1e-9); b = np.clip(b, 1e-9, 1 - 1e-9)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


ALPHA, BETA = 0.9, 0.02
KL0 = (np.where(Y, kl_bern(PI_C, ALPHA), kl_bern(PI_C, BETA))).sum(1)


def hb(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def mutual_info(S):
    """Sum over classes of I(1[c in S]; 1[c in Y]) in bits (what an ideal, Bayes consumer of the list can gain)."""
    ps = S.mean(0)
    p_y_s = (S & Y).sum(0) / np.maximum(S.sum(0), 1)
    p_y_ns = (~S & Y).sum(0) / np.maximum((~S).sum(0), 1)
    return float(np.sum(hb(Y.mean(0)) - ps * hb(p_y_s) - (1 - ps) * hb(p_y_ns)))


I_ORACLE = None


def evaluate(S, name, **kw):
    tp, fp, fn = (S & Y), (S & ~Y), (~S & Y)
    kl = fp.sum(1) * kl_bern(ALPHA, BETA) + fn.sum(1) * kl_bern(BETA, ALPHA)
    P, R = pr(S)
    return dict(strategy=name, **kw, list_len=float(S.sum(1).mean()), precision=float(P), recall=float(R),
                recall_area=float((AREA * S).sum(1).mean()), missed_area=float((AREA * fn).sum(1).mean()),
                fp_rel=float((fp.sum(1) / NYI).mean()), fn_rel=float((fn.sum(1) / NYI).mean()),
                symdiff_rel=float(((fp.sum(1) + fn.sum(1)) / NYI).mean()),
                n_fp=float(fp.sum(1).mean()), kl_gain=float(1 - kl.mean() / KL0.mean()),
                info_ratio=mutual_info(S) / I_ORACLE if I_ORACLE else 1.0)


orac = Y.copy()
orac = cap_by(AREA, orac)
I_ORACLE = mutual_info(orac)
rows = [evaluate(orac, "oracle")]
seg_u = run("seg")
rows.append(evaluate(seg_u, "seg_union"))
rows.append(evaluate(np.roll(seg_u, 1, axis=0), "shuffled"))
rows.append(evaluate(run("seg", "last"), "seg_last"))
rows.append(evaluate(run("pres_thr", thr=0.5), "pres_thr05_union"))
rows.append(evaluate(run("pres_sample"), "pres_sample_union"))
for acc in ("union", "last"):
    rows.append(evaluate(run("topk", acc, 3, 0.3), f"top3_{acc}"))
    rows.append(evaluate(run("agree", acc, thr=0.3), f"agree_{acc}"))
rows.append(evaluate(run("seg", "union", echo=0.0), "seg_union_no_echo"))
rows.append(evaluate(run("seg", "last", echo=0.0), "seg_last_no_echo"))
df = pd.DataFrame(rows)
fit = df.set_index("strategy")

# ---------------------------------------------------------------- three gain models vs the four observed CLIP deltas
# (a) additive closed-world, linear in missed mass and wrong-class mass: solve on seg-union + shuffled
models = []
for lab, col in (("missed area", "missed_area"), ("missed count", "fn_rel")):
    A = np.array([[fit.loc[s_, col], fit.loc[s_, "fp_rel"]] for s_ in ("seg_union", "shuffled")])
    kN, kP = np.linalg.solve(A, [1 - OBS[s_] / OBS["oracle"] for s_ in ("seg_union", "shuffled")])
    pred = OBS["oracle"] * (1 - kN * fit.loc["pres_sample_union", col] - kP * fit.loc["pres_sample_union", "fp_rel"])
    models.append(dict(model=f"additive linear ({lab})", kN=kN, kP=kP, pred_pres_sample=pred, obs_pres_sample=OBS["pres_sample_union"]))
# (b) ideal-consumer information model: CLIP = 2.15 * I(S;Y) / I(Y;Y)
for s_ in ("seg_union", "pres_sample_union", "shuffled"):
    models.append(dict(model=f"information ({s_})", pred=OBS["oracle"] * fit.loc[s_, "info_ratio"], obs=OBS[s_]))
# (c) salient-recall + per-wrong-class cost: CLIP = 2.15 * sr - c_fp * n_fp, with c_fp from the shuffled control
#     (shuffled salient recall sr_sh assumed 0 or 0.05); implied sr of the two real lists
for sr_sh in (0.0, 0.05):
    c_fp = (OBS["oracle"] * sr_sh - OBS["shuffled"]) / fit.loc["shuffled", "n_fp"]
    imp = {s_: (OBS[s_] + c_fp * fit.loc[s_, "n_fp"]) / OBS["oracle"] for s_ in ("seg_union", "pres_sample_union")}
    models.append(dict(model=f"salient recall + FP cost (sr_shuffled={sr_sh})", c_fp=c_fp,
                       implied_sr_seg_union=imp["seg_union"], implied_sr_pres_sample=imp["pres_sample_union"],
                       count_recall_seg_union=fit.loc["seg_union", "recall"],
                       count_recall_pres_sample=fit.loc["pres_sample_union", "recall"]))
mdf = pd.DataFrame(models)
C_FP = float(mdf.c_fp.dropna().iloc[0])

# upper bounds for the precision variants: a variant can gain at most c_fp * (FP removed) over its parent list
PARENT = dict(top3_union="pres_sample_union", top3_last="pres_sample_union", agree_union="seg_union",
              agree_last="seg_union", seg_last="seg_union")
df["parent"] = df.strategy.map(PARENT)
df["clip_upper_bound"] = [OBS[p_] + C_FP * (fit.loc[p_, "n_fp"] - r_.n_fp) if isinstance(p_, str) else np.nan
                          for p_, (_, r_) in zip(df.parent, df.iterrows())]
# hallucination, closed-world identity dH(S) = dH(oracle) + h * FP/|Y| (h from seg-union)
h = (H_SEG - H_OR) / fit.loc["seg_union", "fp_rel"]
df["halluc_pred_closed_world"] = H_OR + h * df.fp_rel

# ---------------------------------------------------------------- top-k sweep and the threshold rule on calibrated q
sw = []
for acc in ("union", "last"):
    for kk in range(1, 11):
        sw.append(evaluate(run("topk", acc, kk, 0.3), f"top{kk}_{acc}", k=kk, accum=acc))
for qs in (0.1, 0.2, 0.3, 0.5, 0.7):
    sw.append(evaluate(run("bayes", "last", qstar=qs), f"calibrated q>{qs} (last)", accum="last", qstar=qs))
swdf = pd.DataFrame(sw)

# ---------------------------------------------------------------- agreement: product of error rates vs stem correlation
ag = []
for rho in (0.0, 0.3, 0.6):
    segL, presL = run("seg", "last", rho=rho), run("pres_thr", "last", thr=0.3, rho=rho)
    A_ = segL & presL
    f = lambda S: (S & ~Y).sum() / (~Y).sum()
    tpr = lambda S: (S & Y).sum() / Y.sum()
    ag.append(dict(rho=rho, fpr_seg=f(segL), fpr_pres=f(presL), fpr_product=f(segL) * f(presL), fpr_agree=f(A_),
                   tpr_seg=tpr(segL), tpr_pres=tpr(presL), tpr_agree=tpr(A_),
                   precision_seg=pr(segL)[0], precision_agree=pr(A_)[0], recall_agree=pr(A_)[1]))
agdf = pd.DataFrame(ag)

df.to_csv(f"{OUT}/toy_f_strategies.csv", index=False)
mdf.to_csv(f"{OUT}/toy_f_gain_models.csv", index=False)
swdf.to_csv(f"{OUT}/toy_f_topk.csv", index=False)
agdf.to_csv(f"{OUT}/toy_f_agreement.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))
ax = axs[0]
for i, acc in enumerate(("union", "last")):
    s_ = swdf[swdf.accum == acc].dropna(subset=["k"])
    ax.plot(s_.k, s_.precision, color=C[i], lw=2, marker="o", ms=4, label=f"precision, top-k {acc}")
    ax.plot(s_.k, s_.recall, color=C[i], lw=1.5, ls="--", marker="s", ms=3, label=f"recall, top-k {acc}")
style(ax, "Top-k presence reads (thr .3)", "k", "precision / recall")
ax.legend(fontsize=6.5, frameon=False)
ax = axs[1]
ax.scatter(df.recall, df.n_fp, s=30, color=C[0])
for _, r_ in df.iterrows():
    ax.annotate(r_.strategy, (r_.recall, r_.n_fp), fontsize=6, color="#333333", xytext=(3, 2), textcoords="offset points")
style(ax, "Strategies: recall vs wrong classes per image", "recall (count)", "wrong classes per image")
ax = axs[2]
ax.plot(agdf.rho, agdf.fpr_agree, color=C[0], lw=2, marker="o", ms=4, label="agree: actual FP rate")
ax.plot(agdf.rho, agdf.fpr_product, color=C[1], lw=2, ls="--", marker="o", ms=4, label="product of the two FP rates")
ax.plot(agdf.rho, agdf.fpr_seg, color="#888888", lw=1, ls=":", label="seg alone")
ax.set_yscale("log")
style(ax, "Agreement: FP rate vs stem correlation", "noise correlation between stems ρ", "FP rate per absent class")
ax.legend(fontsize=6.5, frameon=False)
save(fig, "toy_f_set_precision.png")

pd.set_option("display.width", 260)
print(f"prior mean |Y| = {PI_C.sum():.2f}; seg d = {np.round(SEG_D, 2)}, theta = {np.round(SEG_TH, 2)}; "
      f"presence d_mid = {PRES_D_MID:.2f}, bias = {PRES_BIAS:.2f}; oracle info = {I_ORACLE:.2f} bits\n")
print(df.round(3).to_string(), "\n")
print(mdf.round(3).to_string(), "\n")
print(swdf.round(3).to_string(), "\n")
print(agdf.round(4).to_string())
