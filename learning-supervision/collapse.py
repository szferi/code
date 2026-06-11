#!/usr/bin/env python3
"""Sim B for blog/learning-supervision.md — neural collapse, and whether the supervision
*signal* changes the terminal-phase geometry.

Neural collapse (Papyan, Han & Donoho 2020): trained past zero error, penultimate
features collapse — within-class variability -> 0 (NC1), and the K centred class-mean
directions converge to a simplex equiangular tight frame (NC2), every pair of class
means at cosine -1/(K-1). Open question: with the data held fixed (symmetric, exchangeable
classes carrying no similarity of their own), does the target signal decide that geometry?
We train the same tiny MLP three ways — one-hot, label-smoothed, and soft/taxonomy targets
that put mass alpha on a designated sibling (a distillation teacher's dark knowledge) — and
measure NC1 and the spread of the class-mean cosines (small = symmetric ETF).

Self-contained: runs the simulation and renders the figure with matplotlib. Deterministic
(seed 3 + reproducible-SVG settings); pin matplotlib and re-running re-emits the same SVG.
Output: ../assets/learning-supervision-collapse.svg

Run:  uv run --with numpy --with matplotlib python3 learning-supervision-collapse.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe

BLUE, RED, GREEN = "#2e6f8c", "#b23b3b", "#2e7d52"
INK, CAP, GUIDE, AXIS = "#222", "#555", "#c4c4c4", "#333"
mpl.rcParams.update({
    "svg.hashsalt": "szferi", "svg.fonttype": "none",
    "font.family": "serif", "font.serif": ["Georgia", "Times New Roman", "DejaVu Serif"],
    "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "axes.linewidth": 1.2, "xtick.color": CAP, "ytick.color": CAP,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
})
HALO = [pe.withStroke(linewidth=3, foreground="white")]
COLOURS = {"one-hot": BLUE, "smoothed": GREEN, "soft/taxon.": RED}

# ---- sim params (deterministic) ----
SEED = 3
K, D_IN, P, H, N_PER = 6, 12, 10, 64, 250
BLOB_SD, SEP = 1.10, 6.0
EPOCHS, LR, WD = 700, 3e-3, 1e-4
SMOOTH, ALPHA, REC_EVERY = 0.1, 0.30, 10


def make_data(rng):
    means = np.zeros((K, D_IN))
    for k in range(K):
        means[k, k] = SEP
    X = np.concatenate([means[k] + BLOB_SD * rng.standard_normal((N_PER, D_IN)) for k in range(K)])
    yk = np.concatenate([np.full(N_PER, k) for k in range(K)])
    X = (X - X.mean(0)) / X.std(0)
    perm = rng.permutation(len(X))
    return X[perm], yk[perm]


def init_params(rng):
    he = lambda s: rng.standard_normal(s) * np.sqrt(2.0 / s[0])
    return {"W1": he((D_IN, H)), "b1": np.zeros(H), "W2": he((H, P)), "b2": np.zeros(P),
            "W3": he((P, K)) * 0.1, "b3": np.zeros(K)}


def forward(p, X):
    z1 = X @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0.0)
    feat = a1 @ p["W2"] + p["b2"]; logits = feat @ p["W3"] + p["b3"]
    return logits, feat, (X, z1, a1, feat)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def backward(p, cache, probs, target):
    X, z1, a1, feat = cache; N = X.shape[0]
    dl = (probs - target) / N
    g = {"W3": feat.T @ dl + WD * p["W3"], "b3": dl.sum(0)}
    df = dl @ p["W3"].T
    g["W2"] = a1.T @ df + WD * p["W2"]; g["b2"] = df.sum(0)
    dz1 = (df @ p["W2"].T) * (z1 > 0)
    g["W1"] = X.T @ dz1 + WD * p["W1"]; g["b1"] = dz1.sum(0)
    return g


def nc_metrics(feat, yk):
    mu_g = feat.mean(0)
    mus = np.stack([feat[yk == k].mean(0) for k in range(K)])
    sw = np.mean([((feat[yk == k] - mus[k]) ** 2).sum(1).mean() for k in range(K)])
    sb = (((mus - mu_g) ** 2).sum(1)).mean()
    M = mus - mu_g
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    cos = (Mn @ Mn.T)[np.triu_indices(K, 1)]
    return float(sw / (sb + 1e-12)), float(cos.std())


def train(X, target, rng):
    p = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    yk = target.argmax(1)
    hist = {"epoch": [], "nc1": [], "cos_std": []}
    for ep in range(1, EPOCHS + 1):
        logits, feat, cache = forward(p, X)
        g = backward(p, cache, softmax(logits), target)
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            p[k] -= LR * (m[k] / (1 - b1 ** ep)) / (np.sqrt(v[k] / (1 - b2 ** ep)) + eps)
        if ep % REC_EVERY == 0 or ep == 1:
            nc1, cstd = nc_metrics(feat, yk)
            hist["epoch"].append(ep); hist["nc1"].append(nc1); hist["cos_std"].append(cstd)
    return hist


def one_hot(yk):
    t = np.zeros((len(yk), K)); t[np.arange(len(yk)), yk] = 1.0
    return t


def main():
    rng = np.random.default_rng(SEED)
    X, yk = make_data(rng)
    oh = one_hot(yk)
    signals = {"one-hot": oh,
               "smoothed": (1 - SMOOTH) * oh + SMOOTH / K,
               "soft/taxon.": (1 - ALPHA) * oh + ALPHA * one_hot(yk ^ 1)}
    runs = {name: train(X, t, np.random.default_rng(SEED + 1)) for name, t in signals.items()}
    epochs = runs["one-hot"]["epoch"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.4, 4.3))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.84, bottom=0.13, wspace=0.26)

    for name, col in COLOURS.items():
        axL.plot(epochs, runs[name]["nc1"], color=col, lw=2.5, solid_capstyle="round")
    axL.set_yscale("log")
    axL.set_title("within-class variability  (NC1)", fontsize=13, pad=8)
    axL.set_xlabel("training epoch", fontsize=12)
    axL.text(0.05, 0.06, "all signals collapse", transform=axL.transAxes, color=CAP,
             fontsize=11, path_effects=HALO)

    for name, col in COLOURS.items():
        axR.plot(epochs, runs[name]["cos_std"], color=col, lw=2.5, solid_capstyle="round")
    axR.set_ylim(0, max(v for r in runs.values() for v in r["cos_std"]) * 1.12)
    axR.set_title("distance from a symmetric ETF", fontsize=13, pad=8)
    axR.set_xlabel("training epoch", fontsize=12)
    axR.annotate("taxonomy kept", (epochs[-1], runs["soft/taxon."]["cos_std"][-1]),
                 xytext=(-6, 4), textcoords="offset points", color=RED, fontsize=11,
                 ha="right", fontweight="bold", path_effects=HALO)
    axR.text(epochs[-1] - 8, 0.18, "symmetric ETF", color=GREEN, fontsize=11,
             ha="right", va="bottom", fontweight="bold", path_effects=HALO)
    axR.text(0.04, 0.045, "0 = perfect ETF (all cosines equal)", transform=axR.transAxes,
             color=CAP, fontsize=10, path_effects=HALO)

    for ax in (axL, axR):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, which="major", ls=(0, (2, 3)), lw=0.6, color=GUIDE, zorder=0)

    handles = [plt.Line2D([], [], color=COLOURS[n], lw=2.5) for n in COLOURS]
    fig.legend(handles, list(COLOURS), loc="upper center", ncol=3, frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, 1.0), labelcolor="linecolor")

    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.normpath(os.path.join(here, "..", "assets", "learning-supervision-collapse.svg"))
    fig.savefig(dest, format="svg", metadata={"Date": None})
    if os.environ.get("FIG_PNG"):  # quick raster preview; PNGs are git-ignored
        fig.savefig(dest[:-4] + ".png", dpi=150)
    plt.close(fig)

    print(f"wrote {dest}")
    for name, h in runs.items():
        print(f"  {name:>12}: NC1 final {h['nc1'][-1]:.3f}  cos-std final {h['cos_std'][-1]:.3f}")


if __name__ == "__main__":
    main()
