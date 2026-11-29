#!/usr/bin/env python3
"""Figures of the report and of the repository README (static PNG, white surface, English labels).
All numbers are aggregates recorded during the competition (development-pool utilities, leaderboard scores).

  make_figures.py <output dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
T_BLUE, T_ORANGE, T_AQUA, T_VIOLET, T_YELLOW, T_GRAY = "#dcebfd", "#fde4d5", "#d3f3ec", "#e6e0fa", "#fdf0cf", "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 220, "savefig.dpi": 220, "savefig.facecolor": "white"})
plt.rcParams["hatch.linewidth"] = 0.6


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", name)


# ============================================================================================ diagram kit
# Pictograms for the two diagrams: Go boards, networks as stacks of slabs, vectors, bar glyphs, score matrices, connectors.
# Coordinates are in units of 0.1 inch.
WOOD, WOOD_LINE = "#f3e4c0", "#b89b62"
STONES = [(1, 3, "b"), (3, 3, "w"), (3, 1, "b"), (1, 1, "w"), (2, 2, "b"), (3, 2, "w"), (1, 2, "w")]
DASH = (0, (2.4, 1.7))


def hexmix(c0, c1, t):
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def canvas(w, h):
    """Axes in units of 0.1 inch, equal aspect, no frame."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10); ax.set_ylim(0, h * 10); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def txt(ax, x, y, s, size=8.6, color=INK, weight="normal", ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=8, linespacing=1.22, **kw)


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.8, z=2.0, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls)
    ax.add_patch(p)
    return p


def module(ax, x, y, w, h, n, fc, ec, frozen=False, z=2.0, gap=0.55):
    """A network drawn as n upright slabs (blocks of layers); hatched when its weights are frozen."""
    sw = (w - gap * (n - 1)) / n
    for i in range(n):
        xi = x + i * (sw + gap)
        r = min(0.45, sw / 3)
        if frozen:
            ax.add_patch(FancyBboxPatch((xi, y), sw, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="#ffffff", ec=hexmix(ec, "#ffffff", 0.35),
                                        lw=0, hatch="//////", zorder=z))
            rbox(ax, xi, y, sw, h, "none", ec, lw=1.1, r=r, z=z + 0.01)
        else:
            rbox(ax, xi, y, sw, h, fc, ec, lw=1.1, r=r, z=z)


def board(ax, x, y, s, n=5, stones=(), mark=None, z=3.0):
    """Go board glyph: stones = (column, row, 'b' | 'w'); mark = (column, row, colour) rings the move that was played."""
    ax.add_patch(Rectangle((x, y), s, s, fc=WOOD, ec=WOOD_LINE, lw=0.9, zorder=z))
    m = s * 0.15
    st = (s - 2 * m) / (n - 1)
    for i in range(n):
        ax.plot([x + m, x + s - m], [y + m + i * st] * 2, color=WOOD_LINE, lw=0.5, zorder=z + 0.01, solid_capstyle="butt")
        ax.plot([x + m + i * st] * 2, [y + m, y + s - m], color=WOOD_LINE, lw=0.5, zorder=z + 0.01, solid_capstyle="butt")
    for i, j, c in stones:
        ax.add_patch(Circle((x + m + i * st, y + m + j * st), st * 0.43, fc="#222222" if c == "b" else "#ffffff", ec="#222222", lw=0.6, zorder=z + 0.02))
    if mark is not None:
        i, j, col = mark
        ax.add_patch(Circle((x + m + i * st, y + m + j * st), st * 0.66, fc="none", ec=col, lw=1.6, zorder=z + 0.03))


def boards(ax, x, y, s, k=3, d=0.8, stones=STONES, mark=None, z=3.0):
    """k boards stacked towards the upper right (a set of games); the front board shows a position."""
    for i in range(k - 1, 0, -1):
        board(ax, x + i * d, y + i * d, s, z=z - 0.2 * i)
    board(ax, x, y, s, stones=stones, mark=mark, z=z)


def strip(ax, x, y, n, c, colors, vertical=False, ec="#ffffff", z=3.0):
    """n square cells of side c: a vector or a sequence of tokens."""
    for i in range(n):
        col = colors if isinstance(colors, str) else colors[i % len(colors)]
        ax.add_patch(Rectangle((x, y + i * c) if vertical else (x + i * c, y), c, c, fc=col, ec=ec, lw=0.7, zorder=z))


def bars(ax, x, y, w, h, vals, color, hi=None, hi_color=None, z=3.0):
    """Mini bar chart on a baseline: a distribution over ranks or classes."""
    n, vmax = len(vals), max(vals)
    bw = w / n
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x + i * bw + bw * 0.14, y), bw * 0.72, h * v / vmax, fc=hi_color if i == hi else color, ec="none", zorder=z))
    ax.plot([x - 0.3, x + w + 0.3], [y, y], color=INK2, lw=0.8, zorder=z, solid_capstyle="butt")


def heat(ax, x, y, w, h, M, c0, c1, z=3.0, ec="#ffffff"):
    """Matrix drawn as a grid of cells; values in 0..1 are mixed from colour c0 to colour c1."""
    M = np.asarray(M, float)
    R, C = M.shape
    cw, ch = w / C, h / R
    for r in range(R):
        for c in range(C):
            ax.add_patch(Rectangle((x + c * cw, y + h - (r + 1) * ch), cw, ch, fc=hexmix(c0, c1, float(M[r, c])), ec=ec, lw=0.6, zorder=z))


def node(ax, x, y, r, s, ec, fc="#ffffff", size=11):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.3, zorder=4))
    txt(ax, x, y, s, size=size, color=ec, weight="bold")


def arrow(ax, p0, p1, color=INK2, lw=1.3, ls="-", z=1.5, head=9):
    if ls == "-":
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))
        return
    d = np.subtract(p1, p0)
    u = d / np.hypot(*d)
    ax.plot([p0[0], p1[0] - u[0] * 1.5], [p0[1], p1[1] - u[1] * 1.5], color=color, lw=lw, ls=ls, zorder=z, dash_capstyle="butt")
    ax.add_patch(FancyArrowPatch(tuple(np.subtract(p1, u * 1.6)), p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))


def route(ax, pts, color=INK2, lw=1.3, ls="-", z=1.5, head=9, tip=True):
    """Elbow connector through pts; arrow head on the last segment unless tip is False."""
    last = pts if not tip else pts[:-1]
    ax.plot([p[0] for p in last], [p[1] for p in last], color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="round", solid_capstyle="round")
    if tip:
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z, head=head)


def icon_sigmoid(ax, x, y, s, color):
    t = np.linspace(-5, 5, 50)
    ax.plot([x, x + s], [y + s * 0.08] * 2, color=AXIS, lw=0.8, zorder=4)
    ax.plot(x + (t + 5) / 10 * s, y + s * 0.08 + s * 0.84 / (1 + np.exp(-1.3 * t)), color=color, lw=1.7, zorder=4.1, solid_capstyle="round")


def icon_tree(ax, x, y, s, color):
    pts = [(0.5, 0.93), (0.24, 0.52), (0.76, 0.52), (0.08, 0.09), (0.38, 0.09), (0.62, 0.09), (0.92, 0.09)]
    for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        ax.plot([x + pts[a][0] * s, x + pts[b][0] * s], [y + pts[a][1] * s, y + pts[b][1] * s], color=color, lw=1.1, zorder=4)
    for i, (u, v) in enumerate(pts):
        ax.add_patch(Circle((x + u * s, y + v * s), s * 0.085, fc=color if i < 3 else "#ffffff", ec=color, lw=1.0, zorder=4.1))


def icon_set(ax, x, y, s, color, tint):
    """Two games (rows of move tokens) pooled into one vector."""
    c = s / 5.6
    for k, yy in enumerate((y + s - c, y + s - 2.35 * c)):
        strip(ax, x, yy, 5, c, [tint, hexmix(tint, color, 0.35)][k % 2:] + [tint], ec=color, z=4)
    ax.plot([x + 2.5 * c] * 2, [y + s - 2.5 * c, y + 1.45 * c], color=color, lw=1.1, zorder=4)
    ax.add_patch(Polygon([(x + 2.5 * c - 0.45, y + 1.75 * c), (x + 2.5 * c + 0.45, y + 1.75 * c), (x + 2.5 * c, y + 1.2 * c)], closed=True, fc=color, ec=color, zorder=4))
    strip(ax, x + 1.0 * c, y, 3, c, color, ec="#ffffff", z=4)


MARK = (("o", "#ffffff"), ("^", "#a9a9a9"), ("s", "#3a3a3a"))


def chip(ax, x, y, w, h, s, size=7.6):
    rbox(ax, x, y, w, h, T_GRAY, AXIS, lw=1.0, r=0.6)
    txt(ax, x + w / 2, y + h / 2, s, size=size)


def fig_architecture():
    fig, ax = canvas(7.8, 8.44)
    # =========================================================================== a: training
    rbox(ax, 0.6, 50.6, 76.8, 33.2, "#fbfbfb", GRID, lw=1.0, r=1.2, z=0.5)
    txt(ax, 2.4, 81.3, "a", size=12, weight="bold", ha="left")
    txt(ax, 5.4, 81.3, "Training", size=11, weight="bold", ha="left")
    # ---- 1: encoders
    txt(ax, 2.6, 77.6, "1  Style encoders, GE2E loss", size=9.0, weight="bold", color=BLUE, ha="left")
    chip(ax, 3.0, 71.4, 17.0, 3.4, "6,412 competition players")
    chip(ax, 3.0, 66.8, 17.0, 3.4, "303,815 external players")
    txt(ax, 11.5, 65.2, "KGS · Fox · Tygem", size=7.6, color=INK2)
    route(ax, [(20.0, 73.1), (22.2, 73.1), (22.2, 68.5), (20.0, 68.5)], tip=False)
    arrow(ax, (22.2, 70.7), (24.3, 70.7))
    rbox(ax, 24.6, 65.8, 14.8, 9.8, "#ffffff", AXIS, lw=1.0, r=0.7)
    for r, (m, fc) in enumerate(MARK):
        yy = 72.5 - 3.1 * r
        ax.plot([26.3], [yy + 1.3], marker=m, ms=4.6, mfc=fc, mec=INK, mew=0.8, zorder=5)
        for c in range(4):
            board(ax, 27.9 + 2.8 * c, yy, 2.6, n=4, stones=((1, 2, "b"), (2, 1, "w"), (2, 2, "b")) if (r + c) % 2 else ((1, 1, "b"), (2, 2, "w"), (1, 2, "w")))
    txt(ax, 32.0, 64.3, "P players × 8 games", size=7.6, color=INK2)
    arrow(ax, (39.8, 70.7), (42.8, 70.7))
    module(ax, 43.2, 67.7, 9.0, 6.0, 5, T_BLUE, BLUE)
    txt(ax, 47.7, 66.2, "encoder", size=8.2); txt(ax, 47.7, 64.4, "families A, B, C", size=7.6, color=INK2)
    arrow(ax, (52.6, 70.7), (56.0, 70.7)); txt(ax, 54.2, 72.0, "256-d", size=7.4, color=INK2)
    rbox(ax, 56.4, 65.8, 11.0, 9.8, "#ffffff", AXIS, lw=1.0, r=0.7)
    clusters = (((58.6, 73.2), (59.9, 74.0), (60.2, 72.6), (58.9, 71.9)), ((64.3, 73.6), (65.5, 72.7), (64.0, 72.1), (65.6, 74.1)),
                ((61.3, 68.6), (62.7, 69.2), (62.9, 67.6), (61.6, 67.3)))
    for (m, fc), pts in zip(MARK, clusters):
        cx, cy = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
        ax.add_patch(Circle((cx, cy), 1.9, fc=hexmix(BLUE, "#ffffff", 0.88), ec=hexmix(BLUE, "#ffffff", 0.45), lw=0.8, ls=(0, (2, 1.5)), zorder=3))
        for p in pts:
            ax.plot([p[0]], [p[1]], marker=m, ms=4.4, mfc=fc, mec=INK, mew=0.8, zorder=5)
    txt(ax, 68.6, 72.4, "GE2E loss", size=8.6, weight="bold", ha="left")
    txt(ax, 68.6, 69.2, "same player:\ncloser", size=7.6, color=INK2, ha="left")
    # ---- 2: rank models
    ax.plot([38.6, 38.6], [51.8, 62.0], color=GRID, lw=1.0, zorder=1)
    txt(ax, 2.6, 60.8, "2  Rank models", size=9.0, weight="bold", color=ORANGE, ha="left")
    chip(ax, 3.0, 54.6, 13.6, 3.4, "games + rank labels")
    arrow(ax, (17.0, 56.3), (19.6, 56.3))
    module(ax, 20.0, 53.8, 7.5, 5.0, 4, T_ORANGE, ORANGE)
    arrow(ax, (27.9, 56.3), (30.6, 56.3))
    rbox(ax, 31.0, 53.8, 5.0, 5.0, T_ORANGE, ORANGE, lw=1.1, r=0.6)
    icon_tree(ax, 31.8, 54.6, 3.4, ORANGE)
    txt(ax, 23.75, 52.4, "HumanSL → 10 ranks", size=7.6, color=INK2); txt(ax, 33.5, 52.4, "verifier", size=7.6, color=INK2)
    # ---- 3: scoring parameters
    txt(ax, 40.2, 60.8, "3  Scoring parameters", size=9.0, weight="bold", color=AQUA, ha="left")
    chip(ax, 40.6, 54.6, 15.2, 3.4, "1,593 held-out players")
    arrow(ax, (56.2, 56.3), (58.8, 56.3))
    M3 = [[0.9, 0.2, 0.1], [0.15, 0.85, 0.3], [0.25, 0.1, 0.8]]
    for i in (2, 1, 0):
        heat(ax, 59.4 + 0.8 * i, 53.6 + 0.6 * i, 4.4, 4.4, M3, "#ffffff", AQUA, z=3 - 0.2 * i, ec=hexmix(AQUA, "#ffffff", 0.6))
        ax.add_patch(Rectangle((59.4 + 0.8 * i, 53.6 + 0.6 * i), 4.4, 4.4, fc="none", ec=AQUA, lw=0.9, zorder=3.05 - 0.2 * i))
    txt(ax, 66.8, 56.4, "12 development\npools", size=7.6, color=INK2, ha="left")
    txt(ax, 58.2, 52.4, "fit: PLDA covariance, fusion weights, β", size=7.6, color=INK2)
    # =========================================================================== b: inference
    Y = 0.6
    rbox(ax, 0.6, Y, 76.8, 48.0, "#fbfbfb", GRID, lw=1.0, r=1.2, z=0.5)
    txt(ax, 2.4, Y + 45.5, "b", size=12, weight="bold", ha="left")
    txt(ax, 5.4, Y + 45.5, "Inference", size=11, weight="bold", ha="left")
    txt(ax, 2.6, Y + 41.9, "new pools · 400 questions × 600 candidates", size=8.0, weight="bold", color=INK2, ha="left")
    # ---- inputs
    boards(ax, 3.0, Y + 34.3, 5.2, k=2, d=0.7, mark=(2, 2, BLUE))
    txt(ax, 3.0, Y + 32.9, "question", size=8.2, weight="bold", ha="left"); txt(ax, 3.0, Y + 31.2, "1–5 games", size=7.6, color=INK2, ha="left")
    boards(ax, 3.0, Y + 22.4, 5.2, k=4, d=0.7)
    txt(ax, 3.0, Y + 21.0, "candidate", size=8.2, weight="bold", ha="left"); txt(ax, 3.0, Y + 19.3, "10 games", size=7.6, color=INK2, ha="left")
    route(ax, [(9.4, Y + 37.2), (14.8, Y + 37.2)], tip=False); route(ax, [(10.8, Y + 25.6), (14.8, Y + 25.6)], tip=False)
    route(ax, [(14.8, Y + 25.6), (14.8, Y + 37.2)], tip=False)
    arrow(ax, (14.8, Y + 37.2), (18.0, Y + 37.2)); arrow(ax, (14.8, Y + 25.6), (18.0, Y + 25.6))
    # ---- style branch
    module(ax, 18.5, Y + 34.4, 12.0, 5.6, 6, T_BLUE, BLUE)
    txt(ax, 24.5, Y + 33.0, "94 style encoders", size=8.2)
    arrow(ax, (30.9, Y + 37.2), (35.5, Y + 37.2)); txt(ax, 33.1, Y + 38.4, "256-d", size=7.2, color=INK2)
    rbox(ax, 36.0, Y + 34.0, 13.0, 6.4, T_AQUA, AQUA, lw=1.2, r=0.8)
    txt(ax, 42.5, Y + 38.3, "PLDA score", size=8.6, weight="bold"); txt(ax, 42.5, Y + 35.9, "fused: Σ w · score", size=7.6, color=INK2)
    arrow(ax, (49.4, Y + 37.2), (52.7, Y + 37.2))
    S1 = [[0.9, 0.2, 0.3, 0.1, 0.2], [0.2, 0.3, 0.8, 0.2, 0.1], [0.1, 0.7, 0.3, 0.4, 0.2], [0.3, 0.1, 0.2, 0.2, 0.9], [0.2, 0.2, 0.75, 0.3, 0.1]]
    heat(ax, 53.2, Y + 34.0, 6.4, 6.4, S1, "#ffffff", AQUA, ec=hexmix(AQUA, "#ffffff", 0.6))
    ax.add_patch(Rectangle((53.2, Y + 34.0), 6.4, 6.4, fc="none", ec=AQUA, lw=1.0, zorder=3.5))
    txt(ax, 56.4, Y + 41.6, "style score", size=7.8)
    txt(ax, 56.4, Y + 31.4, "questions ×\ncandidates", size=7.2, color=INK2)
    # ---- rank branch
    module(ax, 18.5, Y + 22.8, 12.0, 5.6, 6, T_ORANGE, ORANGE)
    txt(ax, 24.5, Y + 21.4, "HumanSL fine-tuned", size=8.2); txt(ax, 24.5, Y + 19.6, "10 rank classes", size=7.6, color=INK2)
    arrow(ax, (30.9, Y + 25.6), (35.5, Y + 25.6))
    rbox(ax, 36.0, Y + 22.4, 13.0, 6.4, T_ORANGE, ORANGE, lw=1.2, r=0.8)
    txt(ax, 42.5, Y + 26.7, "rank evidence", size=8.6, weight="bold"); txt(ax, 42.5, Y + 24.3, "overlap C, verifier V", size=7.6, color=INK2)
    arrow(ax, (49.4, Y + 25.6), (52.7, Y + 25.6))
    S2 = [[0.7, 0.5, 0.6, 0.2, 0.3], [0.4, 0.5, 0.7, 0.3, 0.2], [0.3, 0.7, 0.5, 0.5, 0.2], [0.4, 0.2, 0.3, 0.5, 0.7], [0.3, 0.4, 0.7, 0.5, 0.2]]
    heat(ax, 53.2, Y + 22.4, 6.4, 6.4, S2, "#ffffff", ORANGE, ec=hexmix(ORANGE, "#ffffff", 0.6))
    ax.add_patch(Rectangle((53.2, Y + 22.4), 6.4, 6.4, fc="none", ec=ORANGE, lw=1.0, zorder=3.5))
    # ---- composite, assignment, output
    route(ax, [(60.0, Y + 37.2), (65.0, Y + 37.2), (65.0, Y + 33.9)]); route(ax, [(60.0, Y + 25.6), (65.0, Y + 25.6), (65.0, Y + 28.9)])
    node(ax, 65.0, Y + 31.4, 2.4, "+", VIOLET, size=12)
    arrow(ax, (67.4, Y + 31.4), (69.6, Y + 31.4))
    S3 = [[1.0, 0.1, 0.2, 0.05, 0.1], [0.1, 0.2, 0.95, 0.1, 0.05], [0.05, 0.9, 0.2, 0.3, 0.1], [0.2, 0.05, 0.1, 0.1, 1.0], [0.1, 0.1, 0.5, 0.85, 0.05]]
    heat(ax, 70.0, Y + 28.2, 6.4, 6.4, S3, "#ffffff", VIOLET, ec=hexmix(VIOLET, "#ffffff", 0.7))
    ax.add_patch(Rectangle((70.0, Y + 28.2), 6.4, 6.4, fc="none", ec=VIOLET, lw=1.0, zorder=3.5))
    txt(ax, 73.2, Y + 35.9, "composite S", size=7.8)
    arrow(ax, (73.2, Y + 28.0), (73.2, Y + 22.0))
    rbox(ax, 68.8, Y + 12.4, 8.0, 9.2, "#ffffff", VIOLET, lw=1.2, r=0.8)
    ql = [(70.6, Y + 19.6 - 1.9 * i) for i in range(4)]
    cr = [(75.0, Y + 20.2 - 1.6 * i) for i in range(5)]
    for i, j in ((0, 1), (1, 0), (2, 2), (3, 3), (0, 2), (3, 4)):
        ax.plot([ql[i][0], cr[j][0]], [ql[i][1], cr[j][1]], color=AXIS, lw=0.8, zorder=3)
    for i, j in ((0, 0), (1, 2), (2, 1), (3, 4)):
        ax.plot([ql[i][0], cr[j][0]], [ql[i][1], cr[j][1]], color=VIOLET, lw=1.5, zorder=3.2)
    for p in ql:
        ax.add_patch(Circle(p, 0.55, fc=INK, ec=INK, zorder=4))
    for p in cr:
        ax.add_patch(Circle(p, 0.55, fc="#ffffff", ec=INK, lw=0.9, zorder=4))
    txt(ax, 67.6, Y + 18.2, "soft assignment", size=8.6, weight="bold", ha="right")
    txt(ax, 67.6, Y + 16.0, "the whole pool at once", size=7.6, color=INK2, ha="right")
    arrow(ax, (73.2, Y + 12.4), (73.2, Y + 9.8))
    rbox(ax, 67.4, Y + 3.3, 9.0, 6.3, "#ffffff", INK, lw=1.4, r=0.9)
    txt(ax, 71.9, Y + 6.45, "top-5\ncandidates", size=8.2, weight="bold")
    txt(ax, 71.9, Y + 1.9, "submission.csv", size=7.6, color=INK2)
    # ---- original pools
    txt(ax, 2.6, Y + 13.3, "original pools · 400 × 400, 100 games per candidate", size=8.0, weight="bold", color=INK2, ha="left")
    boards(ax, 3.0, Y + 3.4, 4.8, k=4, d=0.7)
    arrow(ax, (10.6, Y + 6.6), (14.6, Y + 6.6))
    module(ax, 15.0, Y + 4.1, 9.0, 5.0, 5, T_BLUE, BLUE)
    txt(ax, 19.5, Y + 2.6, "5 encoders (A)", size=7.8)
    arrow(ax, (24.4, Y + 6.6), (28.2, Y + 6.6))
    rbox(ax, 28.6, Y + 4.1, 12.4, 5.0, T_AQUA, AQUA, lw=1.2, r=0.8); txt(ax, 34.8, Y + 6.6, "Gaussian score", size=8.2)
    arrow(ax, (41.4, Y + 6.6), (45.0, Y + 6.6))
    rbox(ax, 45.4, Y + 4.1, 12.4, 5.0, T_VIOLET, VIOLET, lw=1.2, r=0.8); txt(ax, 51.6, Y + 6.6, "one-to-one", size=8.2)
    arrow(ax, (58.2, Y + 6.6), (67.0, Y + 6.6))
    save(fig, "architecture.png")


def fig_encoders():
    fig, ax = canvas(7.8, 4.36)
    soft = hexmix(BLUE, "#ffffff", 0.6)
    FM = [[0.22] * 5 for _ in range(5)]
    FM[2][2] = 1.0

    def front(yc, frozen, title, tower_label, chan, strip_cols, strip_label, in_label):
        txt(ax, 2.6, yc + 9.2, title, size=9.0, weight="bold", color=BLUE, ha="left")
        boards(ax, 3.0, yc - 3.5, 6.0, k=3, d=0.75, mark=(2, 2, BLUE))
        txt(ax, 6.7, yc - 5.3, in_label, size=7.8, color=INK2, va="top")
        arrow(ax, (11.6, yc), (15.2, yc))
        module(ax, 15.6, yc - 3.2, 15.0, 6.4, 7, T_BLUE, BLUE, frozen=frozen)
        txt(ax, 23.1, yc - 5.3, tower_label, size=8.0, va="top")
        arrow(ax, (31.0, yc), (34.0, yc))
        heat(ax, 34.4, yc - 3.2, 6.4, 6.4, FM, "#ffffff", BLUE, ec="#ffffff")
        ax.add_patch(Rectangle((34.4, yc - 3.2), 6.4, 6.4, fc="none", ec=BLUE, lw=1.0, zorder=3.5))
        txt(ax, 37.6, yc - 5.3, chan, size=7.8, color=INK2, va="top")
        arrow(ax, (41.2, yc), (43.6, yc))
        n = len(strip_cols)
        c = 1.05
        strip(ax, 44.0, yc - n * c / 2, n, c, strip_cols[::-1], vertical=True, ec="#ffffff")
        txt(ax, 44.5, yc + n * c / 2 + 0.6, strip_label, size=7.6, color=INK2, va="bottom")
        return 44.0 + c

    xa = front(31.6, False, "A   Move CNN, trained", "conv + 6 residual blocks", "128 channels",
               [BLUE] * 3 + [soft] * 3, "point ‖ mean", "each own move\n17 + 1 planes")
    xb = front(10.4, True, "B, C   HumanSL trunk, frozen", "18 blocks (b18c384nbt)", "384 channels",
               [BLUE] * 3 + [soft] * 3 + [INK2] * 2, "point ‖ mean\n‖ 8 scalars", "the same\nposition")
    # ---- shared game-level part
    yc = 21.0
    route(ax, [(xa + 0.4, 31.6), (49.4, 31.6), (49.4, 10.4), (xb + 0.4, 10.4)], tip=False)
    arrow(ax, (49.4, yc), (52.6, yc))
    txt(ax, 53.0, 40.8, "Game-level Transformer", size=9.0, weight="bold", color=BLUE, ha="left")
    strip(ax, 53.0, yc - 5.25, 7, 1.5, T_BLUE, vertical=True, ec=BLUE)
    txt(ax, 53.75, yc + 6.1, "one token\nper move", size=7.6, color=INK2, va="bottom")
    arrow(ax, (54.9, yc), (57.6, yc))
    module(ax, 58.0, yc - 6.4, 9.0, 12.8, 4, T_BLUE, BLUE)
    txt(ax, 62.5, yc + 7.0, "Transformer × 4", size=8.2, va="bottom")
    txt(ax, 62.5, yc - 7.2, "+ move-time code", size=7.6, color=INK2, va="top")
    arrow(ax, (67.4, yc), (69.0, yc))
    node(ax, 70.7, yc, 1.6, "μ", BLUE, size=9)
    txt(ax, 70.7, yc - 2.4, "mean,\nlinear,\nL2 norm", size=7.6, color=INK2, va="top")
    arrow(ax, (72.3, yc), (73.8, yc))
    strip(ax, 74.2, yc - 4.5, 6, 1.5, BLUE, vertical=True, ec="#ffffff")
    txt(ax, 74.95, yc + 5.1, "256-d\nembedding", size=7.8, va="bottom")
    # ---- legend
    module(ax, 53.0, 2.2, 3.2, 2.0, 2, T_BLUE, BLUE, frozen=True); txt(ax, 57.0, 3.2, "frozen", size=7.6, color=INK2, ha="left")
    module(ax, 63.4, 2.2, 3.2, 2.0, 2, T_BLUE, BLUE); txt(ax, 67.4, 3.2, "trained", size=7.6, color=INK2, ha="left")
    save(fig, "encoders.png")


# ============================================================================================ charts
def fig_progress():
    rows = [("Baseline: 3 models, cosine similarity", 0.7138, "11/11 13:09", True),
            ("5 models, Gaussian ranking rule", 0.7466, "11/11 14:07", True),
            ("+ one-to-one answers on the original pools", 0.7493, "11/11 15:20", True),
            ("+ rank compatibility from HumanSL", 0.7615, "11/11 18:33", True),
            ("+ opponent rank evidence and pair verifier", 0.7771, "11/11 20:01", True),
            ("+ opening-biased training crops (7 models)", 0.7874, "11/12 02:22", True),
            ("check: bag of 8 verifiers with the old encoders", 0.7652, "11/12 03:18", False),
            ("+ more crop variants (10 models), single verifier", 0.8155, "11/12 10:58", True),
            ("+ PLDA scoring and learned fusion (15 models)", 0.8530, "11/12 14:11", True),
            ("+ external players, longer crops (21 models)", 0.8587, "11/13 10:52", True),
            ("+ HumanSL-token encoders (31 models)", 0.8669, "11/13 15:37", True),
            ("+ regularised token encoders (46 models)", 0.8758, "11/13 16:13", True),
            ("+ more token encoders (54 models)", 0.8775, "11/13 17:25", True),
            ("+ token encoders with external players (78 models)", 0.8834, "11/13 20:11", True),
            ("+ longer joint training (94 models)", 0.8876, "11/14 05:43", True),
            ("+ soft assignment: final file (Private 0.8916)", 0.8937, "11/14 05:44", True)]
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    ys = list(range(len(rows)))[::-1]
    main = [(v, y) for (_n, v, _d, ok), y in zip(rows, ys) if ok]
    ax.plot([m[0] for m in main], [m[1] for m in main], color=BLUE, lw=1.6, zorder=2)
    for (name, v, d, ok), y in zip(rows, ys):
        if ok:
            ax.plot([v], [y], marker="o", ms=6.5, color=BLUE, mec="white", mew=1.2, zorder=3)
        else:
            ax.plot([v], [y], marker="X", ms=8.5, color=RED, mec="white", mew=1.0, zorder=3)
        last = name.startswith("+ soft")
        ax.text(v + 0.004, y, f"{v:.4f}", va="center", ha="left", fontsize=8.4, fontweight="bold" if last else "normal")
        ax.text(0.931, y, d, va="center", ha="right", fontsize=7.6, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.4, color=INK)
    ax.get_yticklabels()[6].set_color(INK2)
    ax.set_xlim(0.70, 0.932); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.text(0.931, len(rows) - 0.35, "upload (UTC+8)", va="bottom", ha="right", fontsize=7.6, color=INK2)
    ax.set_xlabel("Public leaderboard score")
    ax.set_title("Public score of every uploaded version (× = diagnostic upload, withdrawn)")
    save(fig, "public_progress.png")


def fig_ablation():
    ks = ["1", "2", "3", "5"]
    data = {"D2 pools: every question a different player\n(closest to the real new pools)":
            {"fused style score": [0.5871, 0.8081, 0.8912, 0.9450], "+ rank compatibility and verifier": [0.5829, 0.8249, 0.9045, 0.9532],
             "+ soft assignment": [0.6564, 0.8539, 0.9250, 0.9603]},
            "D1 pools: question players drawn with replacement\n(many repeated answers)":
            {"fused style score": [0.5871, 0.7894, 0.8991, 0.9551], "+ rank compatibility and verifier": [0.5905, 0.8036, 0.9124, 0.9558],
             "+ soft assignment": [0.5906, 0.8034, 0.9124, 0.9574]}}
    overall = {0: (0.808, 0.816, 0.849), 1: (0.808, 0.816, 0.816)}
    cols, marks = [BLUE, ORANGE, AQUA], ["o", "s", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True)
    for pi, (ax, (title, series)) in enumerate(zip(axes, data.items())):
        for j, (name, vals) in enumerate(series.items()):
            ax.plot(range(4), vals, color=cols[j], lw=2, marker=marks[j], ms=6.5, mec="white", mew=1.1, label=name, zorder=3 + j)
        first, last = list(series.values())[0], list(series.values())[2]
        for i in range(4):
            ax.text(i - 0.06, last[i] + 0.03, f"{last[i]:.3f}", ha="center", va="bottom", fontsize=7.8, color=INK)
            if abs(last[i] - first[i]) > 0.02:
                ax.text(i + 0.2, first[i] - 0.028, f"{first[i]:.3f}", ha="center", va="top", fontsize=7.8, color=INK2)
        ax.set_xticks(range(4)); ax.set_xticklabels(ks)
        ax.set_xlim(-0.4, 3.4); ax.set_ylim(0.5, 1.02)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("number of games in the question")
        o = overall[pi]
        ax.text(3.35, 0.515, f"all questions:  {o[0]:.3f} → {o[1]:.3f} → {o[2]:.3f}", ha="right", va="bottom", fontsize=8.2, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID))
    axes[0].set_ylabel("Official score on development pools")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 1.07))
    fig.subplots_adjust(wspace=0.06)
    save(fig, "ablation_by_k.png")


def fig_ladder():
    rows = [("Base GE2E encoder (E4b)", 0.465, "A"), ("+ opening-biased crops (open80)", 0.612, "A"), ("+ 64-move crops (openk64)", 0.655, "A"),
            ("+ external players in the batch (ext50)", 0.674, "A"), ("HumanSL-token encoder (kgA)", 0.707, "B"),
            ("+ dropout 0.3, 96-move crops, 60 epochs", 0.728, "B"), ("+ external players, joint loss, 150 epochs", 0.775, "C"),
            ("Fusion of the 94 models (18 non-zero)", 0.808, "F"), ("+ rank compatibility and verifier", 0.816, "F"), ("+ soft assignment (final system)", 0.849, "F")]
    col = {"A": "#84b9f3", "B": "#338ced", "C": "#1b64be", "F": "#0e3d7e"}
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    ys = list(range(len(rows)))[::-1]
    for y, (name, v, fam) in zip(ys, rows):
        ax.barh(y, v, 0.62, color=col[fam], zorder=3)
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold" if fam == "F" else "normal")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.set_xlim(0.0, 1.0); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(2.5, color=AXIS, lw=0.8, ls=(0, (2, 2)))
    ax.text(0.995, 6.0, "single models\n(PLDA scoring)", fontsize=8, color=INK2, ha="right", va="center")
    ax.text(0.995, 1.0, "whole system", fontsize=8, color=INK2, ha="right", va="center")
    ax.set_xlabel("Official score on the D2 development pools (600 candidates × 10 games, 400 questions)")
    ax.set_title("What moved the score: best single model of each step, then the combined system")
    save(fig, "model_ladder.png")


def fig_forest():
    # (label, gain, lo, hi, adopted, note)
    rows = [("PLDA scoring + learned fusion (B2 + F1)", 0.0289, 0.0178, 0.0405, True),
            ("Rank compatibility from HumanSL (R1)", 0.0266, 0.0188, 0.0338, True),
            ("Pair verifier, LightGBM (R6)", 0.0241, 0.0170, 0.0314, True),
            ("HumanSL-token encoder added (kgA)", 0.0203, 0.0135, 0.0273, True),
            ("Opponent-move rank evidence (R1b)", 0.0121, 0.0048, 0.0192, True),
            ("Soft assignment (D1 pools; +0.033 on D2)", 0.0004, -0.0010, 0.0017, True),
            ("Verifier bag of 8 (R12): failed on Public", 0.0086, 0.0028, 0.0143, False),
            ("Cross-validated auxiliary weights (nested check)", 0.0030, -0.0002, 0.0064, False),
            ("Hubness normalisation of candidates (R4)", 0.0023, -0.005, 0.010, False),
            ("Test-time adaptation on the candidate library", 0.0022, -0.0008, 0.0052, False),
            ("Colour-conditional PLDA (two profiles per player)", 0.0019, -0.0018, 0.0058, False),
            ("Two more CNN encoders into the final fusion", -0.0010, -0.0020, -0.0002, False),
            ("Linking questions to each other (R5)", -0.0014, -0.003, 0.0003, False),
            ("Alternative ranking rules (R3)", -0.0024, -0.006, 0.001, False),
            ("Colour mean-centring of embeddings (R2)", -0.0053, -0.012, 0.001, False),
            ("Verifier + nearest-game distances (R8)", -0.011, -0.017, -0.005, False),
            ("Verifier + colour-split features (R9)", -0.014, -0.019, -0.009, False),
            ("Verifier + zero-shot HumanSL statistics (R10)", -0.017, -0.024, -0.011, False),
            ("Verifier + raw-move style statistics (R7)", -0.028, -0.035, -0.020, False)]
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    ys = list(range(len(rows)))[::-1]
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
    for y, (name, g, lo, hi, ok) in zip(ys, rows):
        c = BLUE if ok else ORANGE
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([g], [y], marker="o" if ok else "D", ms=6.5 if ok else 5.5, color=c, mec="white", mew=1.1, zorder=3)
        ax.text(0.0535, y, f"{g:+.4f}", va="center", ha="right", fontsize=8, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=INK)
    ax.set_xlim(-0.038, 0.054); ax.set_xticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04]); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.plot([], [], marker="o", color=BLUE, ms=6.5, mec="white", lw=2, label="adopted (in the final system)")
    ax.plot([], [], marker="D", color=ORANGE, ms=5.5, mec="white", lw=2, label="not adopted / withdrawn")
    ax.legend(loc="lower right", frameon=False, fontsize=8.3, bbox_to_anchor=(0.86, 0.0))
    ax.set_xlabel("Paired gain on the D1 development pools vs the system at the time of the test (95 % bootstrap interval over players)")
    ax.set_title("Successful and unsuccessful experiments")
    save(fig, "experiments_forest.png")


def fig_errors():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ks, vals = ["1 game", "2 games", "3 games", "5 games"], [0.6564, 0.8539, 0.9250, 0.9603]
    ax.bar(range(4), vals, 0.56, color=BLUE, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(ks); ax.set_ylim(0.0, 1.05)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.set_ylabel("Official score (final system)"); ax.set_xlabel("games in the question (D2 pools)")
    ax.set_title("Few-game questions are the weak spot\n", fontsize=9)
    ax = axes[1]
    labs = ["single colour,\n1–3 same-colour\ncandidate games", "single colour,\n4–6", "single colour,\n7 or more", "mixed colours\n(mostly 3–5 games)"]
    vals, ns = [0.581, 0.720, 0.818, 0.919], [349, 1286, 672, 2489]
    ax.bar(range(4), vals, 0.56, color=[ORANGE, BLUE, BLUE, BLUE], zorder=3)
    for i, (v, m) in enumerate(zip(vals, ns)):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i, 0.03, f"n = {m:,}", ha="center", va="bottom", fontsize=7.5, color="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=7.8); ax.set_ylim(0.0, 1.05)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("question colour vs the right candidate's 10 games (all 12 pools)")
    ax.set_title("One-colour questions suffer when the right candidate\nhas few games of that colour", fontsize=9)
    fig.subplots_adjust(wspace=0.14)
    save(fig, "error_analysis.png")


if __name__ == "__main__":
    fig_architecture(); fig_encoders(); fig_progress(); fig_ablation(); fig_ladder(); fig_forest(); fig_errors()
