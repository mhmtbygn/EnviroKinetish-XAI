"""Figure 1: EnviroKinetish-XAI architecture (square, flat vector graphics)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge, RegularPolygon)
from envirokinetish import style as ST

ST.apply()
P = ST.PAL
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "results", "figures")
TXT = "#222222"; MUTED = "#6B6B6B"
STAGE = {"A": "#5A6B7B", "B": P["teal"], "C": P["plum"], "D": P["purple"], "E": P["orange"]}
TINT = {"A": "#F2F4F6", "B": "#EAF4F9", "C": "#F8EDF3", "D": "#F1EEF7", "E": "#FDF3E6"}


def panel(ax, x, y, w, h, key, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018", fc=TINT[key], ec="none", zorder=0))
    ax.add_patch(Circle((x + 0.022, y + h - 0.022), 0.0145, fc=STAGE[key], ec="none", zorder=3))
    ax.text(x + 0.022, y + h - 0.0225, key, ha="center", va="center", color="white", fontsize=8, weight="bold", zorder=4)
    ax.text(x + 0.044, y + h - 0.022, title, ha="left", va="center", color=TXT, fontsize=8.5, weight="bold", zorder=4)


def arrow(ax, p, q, col="#555555", lw=0.9, rad=0.0, ms=9, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def dgraph(ax, pts, edges, cols, r=0.011, ecol="#555555", lw=0.7, ms=6, z=6):
    for i, j in edges:
        p, q = np.array(pts[i]), np.array(pts[j]); v = q - p; L = np.linalg.norm(v); u = v / L
        ax.add_patch(FancyArrowPatch(tuple(p + u * r), tuple(q - u * r * 1.1), arrowstyle="-|>", mutation_scale=ms,
                                     color=ecol, lw=lw, zorder=z, connectionstyle="arc3,rad=0.12"))
    for k, p in enumerate(pts):
        ax.add_patch(Circle(p, r, fc=cols[k], ec="white", lw=0.6, zorder=z + 1))


def icon(ax, cx, cy, kind, col, label):
    R = 0.026
    ax.add_patch(Circle((cx, cy), R, fc=col, ec="none", zorder=4))
    w = "white"
    if kind == "air":
        for dx, dy, rr in ((-0.009, -0.002, 0.007), (0.0, 0.004, 0.009), (0.009, -0.002, 0.007)):
            ax.add_patch(Circle((cx + dx, cy + dy), rr, fc=w, ec="none", zorder=5))
        ax.add_patch(Rectangle((cx - 0.016, cy - 0.009), 0.032, 0.007, fc=w, ec="none", zorder=5))
    elif kind == "water":
        xs = np.linspace(-0.016, 0.016, 40)
        for off in (0.006, -0.004):
            ax.plot(cx + xs, cy + off + 0.004 * np.sin(xs * 400), color=w, lw=1.3, zorder=5, solid_capstyle="round")
    elif kind == "soil":
        for k, off in enumerate((0.008, 0.0, -0.008)):
            ax.add_patch(Rectangle((cx - 0.015, cy + off - 0.0025), 0.03, 0.005, fc=w, ec="none", alpha=1 - 0.25 * k, zorder=5))
    elif kind == "sediment":
        for dx, dy in ((-0.008, -0.006), (0.0, -0.006), (0.008, -0.006), (-0.004, 0.002), (0.004, 0.002), (0.0, 0.009)):
            ax.add_patch(Circle((cx + dx, cy + dy), 0.0035, fc=w, ec="none", zorder=5))
    elif kind == "biota":
        ax.add_patch(Polygon([[cx - 0.014, cy], [cx + 0.004, cy + 0.008], [cx + 0.012, cy], [cx + 0.004, cy - 0.008]], fc=w, ec="none", zorder=5))
        ax.add_patch(Polygon([[cx + 0.011, cy], [cx + 0.018, cy + 0.007], [cx + 0.018, cy - 0.007]], fc=w, ec="none", zorder=5))
    elif kind == "sensor":
        ax.plot([cx, cx], [cy - 0.012, cy + 0.004], color=w, lw=1.3, zorder=5)
        for rr in (0.006, 0.011):
            ax.add_patch(Wedge((cx, cy + 0.004), rr, 30, 150, width=0.0016, fc=w, ec="none", zorder=5))
    elif kind == "field":
        xs = np.linspace(-0.015, 0.015, 30)
        ax.plot(cx + xs, cy - 0.01 + 0.02 * np.exp(-((xs + 0.006) / 0.006) ** 2) + 0.004 * (xs > -0.006), color=w, lw=1.2, zorder=5)
    elif kind == "rate":
        ax.text(cx, cy, r"$k_{ij}$", color=w, ha="center", va="center", fontsize=9, zorder=5, weight="bold")
    ax.text(cx, cy - R - 0.012, label, ha="center", va="top", fontsize=7, color=TXT, zorder=5)


def matrix(ax, x, y, s, M, cmap, label, sub=None):
    n = M.shape[0]; c = s / n
    vmin, vmax = np.nanmin(M), np.nanmax(M)
    for i in range(n):
        for j in range(n):
            v = M[i, j]
            col = "#FFFFFF" if np.isnan(v) else cmap((v - vmin) / (vmax - vmin + 1e-12))
            ax.add_patch(Rectangle((x + j * c, y + (n - 1 - i) * c), c, c, fc=col, ec="white", lw=0.4, zorder=5))
    ax.text(x + s / 2, y + s + 0.012, label, ha="center", va="bottom", fontsize=8, color=TXT, zorder=6)
    if sub:
        ax.text(x + s / 2, y - 0.01, sub, ha="center", va="top", fontsize=6.8, color=MUTED, zorder=6)


def chip(ax, x, y, w, h, col, sym, text):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=col, ec="none", zorder=5))
    ax.text(x + 0.018, y + h / 2, sym, ha="center", va="center", color="white", fontsize=10, weight="bold", zorder=6, family="DejaVu Sans")
    ax.text(x + 0.036, y + h / 2, text, ha="left", va="center", color="white", fontsize=7.5, weight="bold", zorder=6)


def main():
    fig = plt.figure(figsize=(7.2, 7.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    comp = [P["purple"], P["teal"], "#A8784C", P["orange"], "#2F9C8F", P["green"], P["plum"]]

    # ---------------- A inputs
    panel(ax, 0.015, 0.665, 0.33, 0.32, "A", "Environmental inputs")
    items = [("air", P["purple"], "air"), ("water", P["teal"], "water"), ("soil", P["orange"], "soil"), ("sediment", "#A8784C", "sediment"),
             ("biota", P["green"], "biota"), ("field", "#5A6B7B", "field data"), ("sensor", "#8C8C8C", "sensors"), ("rate", P["yellow"], "rates")]
    for k, (kind, col, lab) in enumerate(items):
        icon(ax, 0.062 + (k % 4) * 0.078, 0.885 - (k // 4) * 0.115, kind, col, lab)

    # ---------------- B connectome (three layers)
    panel(ax, 0.365, 0.665, 0.62, 0.32, "B", "Environmental connectome")
    layers = [(0.705, "risk weights W", "#F6E3EE"), (0.775, "observations C", "#ECECEC"), (0.85, "mass transfer A", "#D7EBF4")]
    sk = 0.035
    for y0, lab, col in layers:
        ax.add_patch(Polygon([[0.42, y0], [0.86, y0], [0.86 + sk, y0 + 0.055], [0.42 + sk, y0 + 0.055]], closed=True, fc=col, ec="none", zorder=2))
        ax.text(0.905, y0 + 0.027, lab, fontsize=7, color=TXT, va="center", zorder=3)
    rng = np.random.default_rng(3)
    xs = np.linspace(0.455, 0.845, 7)
    pts = [(x + sk * 0.5, 0.877 + (0.012 if k % 2 else -0.008)) for k, x in enumerate(xs)]
    E = [(0, 1), (1, 2), (2, 1), (2, 3), (3, 4), (4, 3), (1, 5), (5, 6), (3, 6), (6, 2)]
    dgraph(ax, pts, E, comp, r=0.0115, ms=5.5, lw=0.65, z=6)
    for k in (1, 3, 5):   # sensors on observation layer
        ax.plot([pts[k][0], pts[k][0] - 0.012], [pts[k][1] - 0.013, 0.805], color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=4)
        ax.add_patch(RegularPolygon((pts[k][0] - 0.012, 0.802), 3, radius=0.008, fc="#8C8C8C", ec="none", zorder=5))
    for k, h in zip(range(7), (0.4, 0.9, 0.5, 1.0, 0.3, 0.8, 0.6)):   # risk weights as bars
        x0 = pts[k][0] - 0.022
        ax.add_patch(Rectangle((x0 - 0.004, 0.716), 0.008, 0.032 * h, fc=P["plum"], ec="none", zorder=5))
        ax.plot([pts[k][0], x0], [pts[k][1] - 0.013, 0.716 + 0.032 * h], color="#C9A2B8", lw=0.5, zorder=3)
    arrow(ax, (0.335, 0.82), (0.395, 0.82), lw=1.1)

    # ---------------- C mathematical core
    panel(ax, 0.015, 0.365, 0.97, 0.285, "C", "Mathematical core: risk-potential geometry")
    n = 6
    A = np.zeros((n, n))
    for i, j in [(1, 0), (2, 1), (1, 2), (3, 2), (4, 3), (3, 4), (5, 1), (2, 5), (5, 3)]:
        A[i, j] = 0.3 + 0.7 * rng.random()
    np.fill_diagonal(A, -(A.sum(0) + 0.2))
    Am = A.copy(); Am[Am == 0] = np.nan
    matrix(ax, 0.06, 0.43, 0.13, Am, ST.DIV, "kinetic operator A", r"Metzler, $\mathbf{1}^{\mathsf{T}}A=-d^{\mathsf{T}}$")
    R = np.linalg.inv(-A)
    matrix(ax, 0.255, 0.43, 0.13, np.log10(R + 1e-3), ST.SEQ_TEAL, r"resolvent $R=(-A)^{-1}$", "cumulative burdens")
    arrow(ax, (0.2, 0.495), (0.245, 0.495))
    arrow(ax, (0.395, 0.495), (0.44, 0.495))
    # potential landscape: nodes coloured by P, downhill safe / uphill harmful
    Pv = np.linspace(0.05, 1.0, 6)
    px = np.linspace(0.495, 0.695, 6); py = 0.445 + 0.085 * Pv
    for k in range(5):
        ax.plot(px[k:k + 2], py[k:k + 2], color="#CFCFCF", lw=0.8, zorder=5)
    for k in range(6):
        ax.add_patch(Circle((px[k], py[k]), 0.0125, fc=ST.SEQ(0.12 + 0.85 * Pv[k]), ec="white", lw=0.6, zorder=6))
    ax.text(0.595, 0.585, r"risk potential $P=R^{\mathsf{T}}W$", ha="center", fontsize=8, color=TXT)
    ax.text(px[0], py[0] - 0.03, "low P", ha="center", fontsize=6.8, color=MUTED)
    ax.text(px[5], py[5] + 0.02, "high P", ha="center", fontsize=6.8, color=MUTED)
    ax.add_patch(FancyArrowPatch((px[1] - 0.004, py[1] + 0.016), (px[4] - 0.012, py[4] + 0.012), arrowstyle="-|>", mutation_scale=9,
                                 color=ST.HARM, lw=1.4, zorder=7, connectionstyle="arc3,rad=-0.3"))
    ax.add_patch(FancyArrowPatch((px[4] + 0.006, py[4] - 0.016), (px[1] + 0.012, py[1] - 0.014), arrowstyle="-|>", mutation_scale=9,
                                 color=ST.SAFE, lw=1.4, zorder=7, connectionstyle="arc3,rad=-0.3"))
    ax.text(0.548, 0.545, "uphill: harmful", fontsize=7, color=ST.HARM, ha="center")
    ax.text(0.66, 0.43, "downhill: safe", fontsize=7, color=ST.SAFE, ha="center")
    # key relation and identifiability
    ax.add_patch(FancyBboxPatch((0.755, 0.455), 0.205, 0.105, boxstyle="round,pad=0,rounding_size=0.01", fc="white", ec="none", zorder=4))
    ax.text(0.857, 0.528, r"sign $\Delta J$ = sign$(P_j-P_i)$", ha="center", va="center", fontsize=8.5, color=TXT, zorder=5)
    ax.text(0.857, 0.488, "removal: always safe", ha="center", va="center", fontsize=7, color=MUTED, zorder=5)
    ax.text(0.857, 0.415, "sign identifiable?\nsensor placement", ha="center", va="center", fontsize=7, color=MUTED, zorder=5)
    arrow(ax, (0.725, 0.51), (0.75, 0.51))
    arrow(ax, (0.65, 0.695), (0.65, 0.655), lw=1.1)

    # ---------------- D explainable analysis (three branches)
    panel(ax, 0.015, 0.175, 0.97, 0.175, "D", "Explainable analysis")
    xs3 = [0.035, 0.355, 0.675]; w3 = 0.30
    titles = ["KinetiMotif-119 + HyperMotif", "Risk-preserving distillation", "Robust safety certificates"]
    cols3 = [P["purple"], P["orange"], P["teal"]]
    for x0, tt, cc in zip(xs3, titles, cols3):
        ax.add_patch(FancyBboxPatch((x0, 0.19), w3, 0.12, boxstyle="round,pad=0,rounding_size=0.012", fc="white", ec="none", zorder=3))
        ax.text(x0 + w3 / 2, 0.297, tt, ha="center", va="center", fontsize=7.5, color=cc, weight="bold", zorder=5)
    # motifs: chain, reciprocal, cycle, SCC chain
    def mini(pts, edges, col, z=6):
        dgraph(ax, pts, edges, [col] * len(pts), r=0.0075, ms=4.5, lw=0.6, z=z)
    mini([(0.055, 0.235), (0.085, 0.255), (0.115, 0.235)], [(0, 1), (1, 2)], P["teal"])
    mini([(0.135, 0.23), (0.165, 0.26)], [(0, 1), (1, 0)], P["plum"])
    mini([(0.19, 0.23), (0.22, 0.23), (0.205, 0.262)], [(0, 1), (1, 2), (2, 0)], P["orange"])
    for k, x0 in enumerate((0.245, 0.28, 0.315)):
        ax.add_patch(Circle((x0 + 0.005, 0.245), 0.013 if k != 1 else 0.016, fc=[P["green"], P["purple"], P["teal"]][k], ec="none", zorder=5, alpha=1))
        if k < 2:
            arrow(ax, (x0 + 0.02, 0.245), (x0 + 0.03, 0.245), lw=0.7, ms=5)
    ax.text(0.185, 0.203, "119 pathway classes · component chains", ha="center", fontsize=6.8, color=MUTED, zorder=6)
    # RPKD: big graph -> small graph
    rng2 = np.random.default_rng(8)
    big = [(0.375 + 0.09 * rng2.random(), 0.215 + 0.065 * rng2.random()) for _ in range(12)]
    for i in range(12):
        for j in rng2.choice(12, 2, replace=False):
            if i != j:
                ax.plot([big[i][0], big[j][0]], [big[i][1], big[j][1]], color="#C8C8C8", lw=0.5, zorder=4)
    for p in big:
        ax.add_patch(Circle(p, 0.0055, fc="#9AA5AF", ec="none", zorder=5))
    for k in (0, 3, 7):
        ax.add_patch(Circle(big[k], 0.0065, fc=P["orange"], ec="none", zorder=6))
    arrow(ax, (0.475, 0.245), (0.515, 0.245), col=P["orange"], lw=1.2)
    small = [(0.54, 0.225), (0.575, 0.268), (0.6, 0.222)]
    mini(small, [(0, 1), (1, 2), (2, 0), (0, 2)], P["orange"])
    ax.text(0.505, 0.203, "J, P and every decision kept exactly", ha="center", fontsize=6.8, color=MUTED, zorder=6)
    tt_ = np.linspace(0, 1, 40); ax.plot(0.615 + 0.05 * tt_, 0.225 + 0.045 * tt_ * np.exp(-4 * tt_) * 3, color=P["dark"], lw=0.8, zorder=6)
    ax.plot(0.615 + 0.05 * tt_, 0.225 + 0.045 * tt_ * np.exp(-4 * tt_) * 3, color=P["orange"], lw=0.8, ls=(0, (2, 1.2)), zorder=7)
    # robust: intervals on potentials with check
    for k, (lo, hi, ok) in enumerate(((0.2, 0.45, True), (0.55, 0.85, True), (0.35, 0.7, False))):
        x0 = 0.71 + k * 0.045
        ax.add_patch(Rectangle((x0, 0.215 + 0.06 * lo), 0.016, 0.06 * (hi - lo), fc=P["teal"] if ok else "#BBBBBB", ec="none", zorder=5))
    ax.plot([0.7, 0.85], [0.215 + 0.06 * 0.5] * 2, color=MUTED, lw=0.5, ls=(0, (2, 1.5)), zorder=4)
    ax.add_patch(Polygon([[0.88, 0.27], [0.93, 0.27], [0.93, 0.24], [0.905, 0.215], [0.88, 0.24]], fc=P["teal"], ec="none", zorder=5))
    ax.plot([0.892, 0.902, 0.92], [0.247, 0.236, 0.258], color="white", lw=1.4, zorder=6, solid_capstyle="round")
    ax.text(0.825, 0.203, "exact ranges of P under rate uncertainty", ha="center", fontsize=6.8, color=MUTED, zorder=6)
    for xa in (0.29, 0.505, 0.825):
        arrow(ax, (xa, 0.372), (xa, 0.318), lw=0.9)

    # ---------------- E EIX decision outputs
    panel(ax, 0.015, 0.012, 0.97, 0.15, "E", "EIX: environmental intervention explanation")
    chip(ax, 0.04, 0.068, 0.13, 0.036, P["green"], "✓", "safe")
    chip(ax, 0.18, 0.068, 0.13, 0.036, P["red"], "✕", "harmful")
    chip(ax, 0.04, 0.024, 0.13, 0.036, P["orange"], "!", "paradoxical")
    chip(ax, 0.18, 0.024, 0.13, 0.036, "#8C8C8C", "?", "uncertain")
    # motif-resolved explanation bar
    parts = [(0.30, P["teal"]), (0.22, P["purple"]), (0.18, P["orange"]), (-0.12, P["plum"]), (0.1, "#2F9C8F")]
    x0 = 0.38; ax.text(0.38, 0.108, "how much, why, where: exact attribution", fontsize=7, color=TXT)
    for v, c in parts:
        if v > 0:
            ax.add_patch(Rectangle((x0, 0.072), 0.2 * v, 0.02, fc=c, ec="white", lw=0.6, zorder=5)); x0 += 0.2 * v
    ax.add_patch(Rectangle((0.38, 0.044), 0.2 * 0.12, 0.02, fc=P["plum"], ec="white", lw=0.6, zorder=5, hatch="////"))
    ax.text(0.38 + 0.03, 0.054, "offsetting pathway", fontsize=6.8, color=MUTED, va="center")
    ax.text(0.38, 0.02, "transfers · removals · media · motifs", fontsize=6.8, color=MUTED)
    # removed vs moved
    ax.text(0.66, 0.108, "removed or moved?", fontsize=7, color=TXT)
    for k, (lab, v, c) in enumerate((("sinks", 0.7, P["green"]), ("media", 0.45, P["orange"]))):
        ax.add_patch(Rectangle((0.66, 0.072 - k * 0.03), 0.1, 0.018, fc="#ECECEC", ec="none", zorder=4))
        ax.add_patch(Rectangle((0.66, 0.072 - k * 0.03), 0.1 * v, 0.018, fc=c, ec="none", zorder=5))
        ax.text(0.765, 0.081 - k * 0.03, lab, fontsize=6.8, color=MUTED, va="center")
    ax.text(0.835, 0.108, "verified", fontsize=7, color=TXT)
    ax.text(0.835, 0.077, "Σ attributions = ΔJ", fontsize=7, color=MUTED)
    ax.text(0.835, 0.051, "mass balance", fontsize=7, color=MUTED)
    ax.text(0.835, 0.025, "reduced model agrees", fontsize=7, color=MUTED)
    for xa in (0.29, 0.505, 0.825):
        arrow(ax, (xa, 0.19), (xa, 0.148), lw=0.9)
    for ext, kw in (("png", {"dpi": 600}), ("svg", {}), ("pdf", {})):
        fig.savefig(os.path.join(FIG, f"Figure_01_architecture.{ext}"), **kw)
    return fig


if __name__ == "__main__":
    main()
