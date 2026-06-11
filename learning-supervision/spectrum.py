#!/usr/bin/env python3
"""A figure for blog/learning-supervision.md — the supervision axis as a spectrum.

Static, deterministic diagram (no data): the training signal ranges from a full label
on every example (supervised) to none (unsupervised), with self-supervision — labels
manufactured from the data — in between. Reinforcement is a different KIND of signal
(a reward), shown apart. Self-contained: this axis only, no cross-axis pointer.
Output: ../assets/learning-supervision-spectrum.svg
"""
import os

BLUE = "#2e6f8c"
RED = "#b23b3b"
GREEN = "#2e7d52"
INK = "#222"
AXIS = "#333"
GUIDE = "#c4c4c4"
CAP = "#555"
W, H = 820, 396


def txt(x, y, s, color=INK, size=13, anchor="start", weight="normal", halo=True):
    h = (' paint-order="stroke" stroke="#fff" stroke-width="3" stroke-linejoin="round"'
         if halo else "")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="Georgia, \'Times New Roman\', serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{h}>{s}</text>')


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Georgia, \'Times New Roman\', serif">', f'<rect width="{W}" height="{H}" fill="#fff"/>']
    o.append(txt(W / 2, 36, "The supervision axis: where the training signal comes from",
                 INK, 16.5, "middle", "bold"))
    o.append(txt(W / 2, 58, "how much of the answer is given — from a label on every example to none",
                 CAP, 12.5, "middle"))

    y = 146
    x0, x1 = 96, 716
    o.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{AXIS}" stroke-width="1.6"/>')
    o.append(txt(x0 - 4, y - 16, "every example labelled", BLUE, 11.5, "start"))
    o.append(txt(x1, y - 16, "no labels", RED, 11.5, "end"))

    nodes = [
        (168, "supervised", BLUE, "labels y are given"),
        (348, "semi-supervised", INK, "few labels, many unlabelled"),
        (520, "self-supervised", GREEN, "labels made from the data"),
        (668, "unsupervised", RED, "structure only, no y"),
    ]
    for x, name, col, desc in nodes:
        o.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{col}" stroke="#fff" stroke-width="1.4"/>')
        o.append(txt(x, y - 16, name, col, 13.5, "middle", "bold") if name != "supervised" and name != "unsupervised"
                 else txt(x, y + 30, name, col, 13.5, "middle", "bold"))
        o.append(txt(x, y + (48 if name in ("supervised", "unsupervised") else 30), desc, CAP, 11.5, "middle"))

    # self-supervised callout (the engine under foundation models)
    o.append(txt(520, y - 34, "the engine under foundation models", GREEN, 11, "middle"))

    # transfer note
    ty = 236
    o.append(f'<line x1="96" y1="{ty-20}" x2="724" y2="{ty-20}" stroke="{GUIDE}" stroke-width="1" stroke-dasharray="2,3"/>')
    o.append(txt(96, ty, "transfer / fine-tuning", BLUE, 13, "start", "bold"))
    o.append(txt(252, ty, "— pre-train self-supervised on a mountain of data, then fine-tune supervised on the task you want.",
                 INK, 12, "start"))

    # reinforcement: a different kind of signal, set apart
    bx, by, bw, bh = 96, 286, 628, 64
    o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="7" fill="#f6e9e8" stroke="{RED}" stroke-width="1.4"/>')
    o.append(txt(bx + 16, by + 26, "reinforcement", RED, 13.5, "start", "bold"))
    o.append(txt(bx + 16, by + 48,
                 "a different kind of signal: a scalar reward, not a label — delayed, arriving after many actions, with no per-step answer key.",
                 INK, 12, "start"))

    o.append('</svg>')
    return "\n".join(o) + "\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.normpath(os.path.join(here, "..", "assets", "learning-supervision-spectrum.svg"))
    with open(dest, "w") as f:
        f.write(build())
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
