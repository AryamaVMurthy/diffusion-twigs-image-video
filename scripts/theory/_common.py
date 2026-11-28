"""Shared helpers for the twig-theory CPU toys (docs/twigs_theory_ext.md).

Conventions: rectified flow x_t = (1-t) x0 + t eps, velocity v = (x_t - x0_hat)/t,
sampling integrates t from 1 to 0 with Euler steps.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs", "results", "theory")
os.makedirs(OUT, exist_ok=True)

# categorical slots 1..6 of the reference palette (fixed order, never cycled)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK = "#333333"
GRID = "#dddddd"


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)
    if title:
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


# ---------------------------------------------------------------- Gaussian algebra
class GVec:
    """Jointly Gaussian variables as linear maps M (dim x D) of a base w ~ N(0, I_D)."""

    def __init__(self):
        self.blocks = {}  # name -> (start, size) of base noise
        self.D = 0

    def noise(self, name, size):
        self.blocks[name] = (self.D, size)
        self.D += size

    def basis(self, name):
        s, n = self.blocks[name]
        M = np.zeros((n, self.D))
        M[:, s : s + n] = np.eye(n)
        return M


def cov(Ma, Mb):
    return Ma @ Mb.T


def cond_cov(Mx, Mobs):
    """Cov(x | obs) for x = Mx w, obs = Mobs w (pseudo-inverse for singular obs)."""
    if Mobs is None or Mobs.shape[0] == 0:
        return cov(Mx, Mx)
    Sxo = cov(Mx, Mobs)
    Soo = cov(Mobs, Mobs)
    return cov(Mx, Mx) - Sxo @ np.linalg.pinv(Soo, rcond=1e-10) @ Sxo.T


def coef(Mx, Mobs):
    """Linear MMSE coefficients K with E[x|obs] = K obs."""
    return cov(Mx, Mobs) @ np.linalg.pinv(cov(Mobs, Mobs), rcond=1e-10)


def mse(Mx, Mobs):
    return float(np.trace(cond_cov(Mx, Mobs)))


def stack(*Ms):
    Ms = [m for m in Ms if m is not None]
    return np.vstack(Ms) if Ms else None


# ---------------------------------------------------------------- 1-D mixtures
def npdf(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


def mix_resp(x, t, mus, sig0s, pis):
    """Responsibilities r_k(x_t) for a 1-D Gaussian-mixture x0 under rectified flow.
    mus, sig0s, pis: arrays of shape (K,) or (N, K)."""
    a = (1 - t) * mus
    v = (1 - t) ** 2 * sig0s**2 + t**2
    logp = np.log(np.maximum(pis, 1e-300)) - 0.5 * (x[:, None] - a) ** 2 / v - 0.5 * np.log(v)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def comp_x0hat(x, t, mus, sig0s):
    """E[x0 | x_t, k] for each component, shape (N, K)."""
    v = (1 - t) ** 2 * sig0s**2 + t**2
    return mus + (1 - t) * sig0s**2 / v * (x[:, None] - (1 - t) * mus)


def mix_x0hat(x, t, mus, sig0s, pis):
    r = mix_resp(x, t, mus, sig0s, pis)
    return (r * comp_x0hat(x, t, mus, sig0s)).sum(axis=1)


def w1_1d(a, b):
    """1-D Wasserstein-1 between equal-size samples."""
    n = min(len(a), len(b))
    return float(np.mean(np.abs(np.sort(a[:n]) - np.sort(b[:n]))))
