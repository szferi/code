#!/usr/bin/env python3
"""Illustrative figure for blog/learning-data-schedule.md — catastrophic forgetting and
a partial fix (EWC).

A deterministic two-task toy with closed-form curves (no RNG): the model trains on Task A
(t in 0..50), then on Task B (t in 50..100). Accuracy on Task A collapses under plain SGD
when B starts (catastrophic forgetting); an EWC-style penalty that protects the weights
that mattered holds much of it. Task B accuracy is shown as it is learned. The curves are
exponentials, illustrative rather than measured.

Self-contained; deterministic (reproducible-SVG settings); pin matplotlib and re-running
re-emits the same SVG. Output: ../assets/learning-data-schedule-forgetting.svg

Run:  uv run --with numpy --with matplotlib python3 learning-data-schedule-forgetting.py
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
SWITCH = 50.0


def main():
    tA = np.linspace(0, SWITCH, 120)
    tB = np.linspace(SWITCH, 100, 120)
    a_phaseA = 96.0 - 46.0 * np.exp(-tA / 11.0)
    a_sgd = 52.0 + 44.0 * np.exp(-(tB - SWITCH) / 8.5)
    a_ewc = 84.0 + 12.0 * np.exp(-(tB - SWITCH) / 11.0)
    b_curve = 93.0 - 43.0 * np.exp(-(tB - SWITCH) / 10.0)
    start = a_phaseA[-1]

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.13)

    ax.axvline(SWITCH, color=INK, lw=1.2, ls=(0, (5, 4)))
    ax.text(SWITCH / 2, 101.5, "train on Task A", color=CAP, fontsize=12, ha="center")
    ax.text((SWITCH + 100) / 2, 101.5, "train on Task B", color=CAP, fontsize=12, ha="center")

    ax.plot(tA, a_phaseA, color=INK, lw=2.6, solid_capstyle="round")
    ax.plot(np.r_[SWITCH, tB], np.r_[start, a_ewc], color=GREEN, lw=2.8, solid_capstyle="round")
    ax.plot(np.r_[SWITCH, tB], np.r_[start, a_sgd], color=RED, lw=2.8, solid_capstyle="round")
    ax.plot(tB, b_curve, color=BLUE, lw=2.6, solid_capstyle="round")

    ax.text(99, a_ewc[-1] + 1.5, "Task A, with EWC", color=GREEN, fontsize=12,
            ha="right", fontweight="bold", path_effects=HALO)
    ax.text(99, a_sgd[-1] - 3.0, "Task A, plain SGD", color=RED, fontsize=12,
            ha="right", fontweight="bold", path_effects=HALO)
    ax.text(99, b_curve[-1] + 1.5, "Task B", color=BLUE, fontsize=12,
            ha="right", fontweight="bold", path_effects=HALO)

    ax.set_xlim(0, 100); ax.set_ylim(45, 100)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xticks([])
    ax.set_xlabel("training progress  →", fontsize=13)
    ax.set_ylabel("accuracy (%)", fontsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", which="major", ls=(0, (2, 3)), lw=0.6, color=GUIDE, zorder=0)

    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.normpath(os.path.join(here, "..", "assets", "learning-data-schedule-forgetting.svg"))
    fig.savefig(dest, format="svg", metadata={"Date": None})
    if os.environ.get("FIG_PNG"):  # quick raster preview; PNGs are git-ignored
        fig.savefig(dest[:-4] + ".png", dpi=150)
    plt.close(fig)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
