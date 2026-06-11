#!/usr/bin/env python3
"""Sim A for blog/learning-data-schedule.md — the bias-variance tradeoff of the data
schedule under concept drift, scored prequentially (test-then-train).

Open question: under a drifting target, how fast should a model update? Too slow is
stale (lag/bias); too fast chases noise (misadjustment/variance). There is an interior
optimum whose location grows with the drift — the classic adaptive-filtering tracking
tradeoff, restated as batch-vs-online learning.

Stream: stationary inputs x_t ~ N(0, I_d); the concept w_t random-walks on the unit
sphere (knob = per-step drift), so |w_t| = 1 and the target y_t = w_t . x_t + noise
drifts non-periodically (real concept drift). Learner: normalised LMS with step eta
(memory ~ 1/eta), warm-started by a ridge fit on the first N0 samples. We sweep eta at
three drift rates and record prequential MSE.

Self-contained: runs the simulation and renders the figure with matplotlib. Deterministic
(fixed seed + reproducible-SVG settings); pin matplotlib (see requirements) and re-running
re-emits the same SVG. Output: ../assets/learning-data-schedule-drift.svg

Run:  uv run --with numpy --with matplotlib python3 learning-data-schedule-drift.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

# ---- house style + deterministic SVG ----
BLUE, RED, GREEN = "#2e6f8c", "#b23b3b", "#2e7d52"
NEUTRAL, INK, CAP, GUIDE, AXIS = "#444", "#222", "#555", "#c4c4c4", "#333"
mpl.rcParams.update({
    "svg.hashsalt": "szferi", "svg.fonttype": "none",
    "font.family": "serif", "font.serif": ["Georgia", "Times New Roman", "DejaVu Serif"],
    "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "axes.linewidth": 1.2, "xtick.color": CAP, "ytick.color": CAP,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
})
HALO = [pe.withStroke(linewidth=3, foreground="white")]

# ---- simulation params (deterministic) ----
SEED = 11
D, T, N0, NOISE_SD = 10, 5000, 400, 0.30
SIGMAS = [0.0, 0.010, 0.035]
LABELS = ["no drift", "slow drift", "fast drift"]
COLOURS = {"no drift": NEUTRAL, "slow drift": BLUE, "fast drift": RED}
ETAS = np.geomspace(0.004, 1.6, 19)
RIDGE = 1e-2


def make_stream(sigma, rng):
    w = rng.standard_normal(D); w /= np.linalg.norm(w)
    X = rng.standard_normal((T, D)); y = np.empty(T)
    for t in range(T):
        if sigma > 0.0:
            w = w + sigma * rng.standard_normal(D); w /= np.linalg.norm(w)
        y[t] = X[t] @ w
    return X, y + NOISE_SD * rng.standard_normal(T)


def ridge_fit(Xs, ys):
    return np.linalg.solve(Xs.T @ Xs + RIDGE * np.eye(Xs.shape[1]), Xs.T @ ys)


def prequential_online(X, y, eta):
    w = ridge_fit(X[:N0], y[:N0]); se = 0.0
    for t in range(N0, T):
        x, yt = X[t], y[t]; pred = x @ w
        se += (pred - yt) ** 2
        w = w + eta * (yt - pred) * x / (1.0 + x @ x)
    return se / (T - N0)


def main():
    floor = NOISE_SD ** 2
    curves, opt = {}, {}
    for sigma, lab in zip(SIGMAS, LABELS):
        rng = np.random.default_rng(SEED + int(sigma * 1000))
        X, y = make_stream(sigma, rng)
        row = np.array([prequential_online(X, y, e) for e in ETAS])
        curves[lab] = row
        j = int(row.argmin())
        opt[lab] = (float(ETAS[j]), float(row[j]))

    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.96, bottom=0.16)
    ax.set_xscale("log"); ax.set_yscale("log")

    ax.axhline(floor, color=GREEN, lw=1.1, ls=(0, (5, 4)), zorder=1)
    ax.text(1.55, floor * 0.93, "irreducible noise floor", color=GREEN,
            fontsize=10.5, ha="right", va="top", path_effects=HALO)

    for lab in LABELS:
        ax.plot(ETAS, curves[lab], color=COLOURS[lab], lw=2.6, label=lab, zorder=3,
                solid_capstyle="round")
        ex, em = opt[lab]
        ax.plot([ex], [em], "o", color=GREEN, ms=7.5, mec="white", mew=1.3, zorder=5)

    ax.set_xlim(0.004, 1.6); ax.set_ylim(0.075, 1.8)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1.0]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.03", "0.1", "0.3", "1"]))
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.1", "0.2", "0.5", "1"]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", ls=(0, (2, 3)), lw=0.6, color=GUIDE, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("adaptation rate  η   (effective memory ≈ 1/η)  →", fontsize=13)
    ax.set_ylabel("prequential MSE", fontsize=13)
    ax.text(0.0, -0.155, "← batch-like", transform=ax.transAxes, color=CAP, fontsize=11, ha="left")
    ax.text(1.0, -0.155, "reactive →", transform=ax.transAxes, color=CAP, fontsize=11, ha="right")

    handles = [Line2D([], [], color=COLOURS[l], lw=2.6) for l in LABELS]
    handles.append(Line2D([], [], marker="o", color="none", markerfacecolor=GREEN,
                          markeredgecolor="white", markersize=8))
    ax.legend(handles, LABELS + ["optimal rate"], loc="upper right", frameon=False,
              fontsize=11.5, handlelength=1.5, labelcolor="linecolor")

    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.normpath(os.path.join(here, "..", "assets", "learning-data-schedule-drift.svg"))
    fig.savefig(dest, format="svg", metadata={"Date": None})
    if os.environ.get("FIG_PNG"):  # quick raster preview; PNGs are git-ignored
        fig.savefig(dest[:-4] + ".png", dpi=150)
    plt.close(fig)

    print(f"wrote {dest}")
    print(f"noise floor MSE = {floor:.3f}")
    for lab in LABELS:
        print(f"  {lab:>10}: eta* = {opt[lab][0]:.4f}  MSE* = {opt[lab][1]:.3f}")


if __name__ == "__main__":
    main()
