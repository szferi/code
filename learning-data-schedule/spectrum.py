#!/usr/bin/env python3
"""A figure for blog/learning-data-schedule.md — the data-schedule axis as one knob.

Static, deterministic diagram (no data): the batch size b is the single knob, and the
named cadences are positions on it (b=N batch -> b=1 online), with streaming as the
unbounded extension and continual learning as the case where the task itself grows.
Self-contained: this axis only, no cross-axis pointer.
Output: ../assets/learning-data-schedule-spectrum.svg
"""
import os

BLUE = "#2e6f8c"
RED = "#b23b3b"
GREEN = "#2e7d52"
INK = "#222"
AXIS = "#333"
GUIDE = "#c4c4c4"
CAP = "#555"
W, H = 820, 392


def txt(x, y, s, color=INK, size=13, anchor="start", weight="normal", halo=True):
    h = (' paint-order="stroke" stroke="#fff" stroke-width="3" stroke-linejoin="round"'
         if halo else "")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="Georgia, \'Times New Roman\', serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{h}>{s}</text>')


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Georgia, \'Times New Roman\', serif">', f'<rect width="{W}" height="{H}" fill="#fff"/>']
    o.append(txt(W / 2, 36, "The data-schedule axis: one gradient update, every cadence",
                 INK, 16.5, "middle", "bold"))
    o.append(txt(W / 2, 58, "batch size b is the only knob — the named modes are positions on it",
                 CAP, 12.5, "middle"))

    # spine
    y = 150
    x0, x1 = 92, 730
    o.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{AXIS}" stroke-width="1.6"/>')
    o.append(f'<polygon points="{x1},{y} {x1-12},{y-5} {x1-12},{y+5}" fill="{AXIS}"/>')
    nodes = [
        (175, "batch", BLUE, "all data, each step", "b = N"),
        (360, "mini-batch", BLUE, "N/b steps / epoch", "1 ≪ b ≪ N"),
        (545, "online", RED, "one example, once", "b = 1"),
        (685, "streaming", RED, "bounded memory", "b > 1, endless"),
    ]
    for x, name, col, desc, btag in nodes:
        o.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{col}" stroke="#fff" stroke-width="1.4"/>')
        o.append(txt(x, y - 16, name, col, 14, "middle", "bold"))
        o.append(txt(x, y + 26, desc, CAP, 11.5, "middle"))
        o.append(txt(x, y + 44, btag, INK, 11, "middle"))

    # continual callout
    cy = 244
    o.append(f'<line x1="92" y1="{cy-22}" x2="728" y2="{cy-22}" stroke="{GUIDE}" stroke-width="1" stroke-dasharray="2,3"/>')
    o.append(txt(92, cy, "When the task itself grows", GREEN, 13.5, "start", "bold"))
    o.append(txt(300, cy, "— new classes, new tasks — the schedule becomes",
                 INK, 12.5, "start"))
    o.append(txt(92, cy + 22, "continual / incremental learning,", INK, 12.5, "start", "bold"))
    o.append(txt(312, cy + 22, "and SGD overwriting old weights shows up as catastrophic forgetting.",
                 INK, 12.5, "start"))

    # recipe tags
    ry = 322
    o.append(txt(92, ry, "federated", BLUE, 12.5, "start", "bold"))
    o.append(txt(176, ry, "— a mini-batch schedule scattered across devices that never share raw data.",
                 CAP, 12, "start"))
    o.append(txt(92, ry + 22, "active", BLUE, 12.5, "start", "bold"))
    o.append(txt(150, ry + 22, "— the schedule becomes a loop: the model picks which example to label next.",
                 CAP, 12, "start"))

    o.append('</svg>')
    return "\n".join(o) + "\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.normpath(os.path.join(here, "..", "assets", "learning-data-schedule-spectrum.svg"))
    with open(dest, "w") as f:
        f.write(build())
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
