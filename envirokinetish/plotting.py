"""Plotting helpers: circular connectivity (chord) diagrams and motif glyphs."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch, Circle
from matplotlib.path import Path

from .style import GROUP_COLORS, SAFE, HARM  # unified Nature-style palette


def circle_layout(nodes, groups, gap=0.35):
    order = []
    seen = []
    for g in groups.values():
        if g not in seen:
            seen.append(g)
    for g in seen:
        order += [v for v in nodes if groups[v] == g]
    m = len(order); ng = len(seen)
    step = (2 * np.pi - ng * gap) / m
    ang = {}
    a = np.pi / 2
    cur = None
    for v in order:
        if groups[v] != cur:
            if cur is not None:
                a -= gap
            cur = groups[v]
        ang[v] = a
        a -= step
    return ang, seen


def chord(ax, nodes, groups, edges, title=None, label_size=7, node_size=28, curvature=0.15,
          group_colors=GROUP_COLORS, radius=1.0, show_group_arcs=True):
    """edges: list of (src, dst, width, color, alpha). Directed curves bend through the
    interior; a small arrowhead marks the receiving end."""
    ang, seen = circle_layout(nodes, groups)
    pos = {v: radius * np.array([np.cos(a), np.sin(a)]) for v, a in ang.items()}
    for s, t, w, col, al in sorted(edges, key=lambda e: e[2]):
        p0, p2 = pos[s], pos[t]
        p1 = curvature * (p0 + p2) / 2
        path = Path([p0, p1, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        ax.add_patch(PathPatch(path, fc="none", ec=col, lw=w, alpha=al, capstyle="round", zorder=2))
        # arrowhead near the target
        tt = 0.93
        q = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * p1 + tt ** 2 * p2
        ax.add_patch(FancyArrowPatch(q, p2 * 0.985, arrowstyle="-|>", mutation_scale=4 + 1.5 * w, color=col,
                                     lw=0, alpha=al, zorder=3))
    for v, p in pos.items():
        c = group_colors[groups[v]]
        ax.add_patch(Circle(p, 0.035 * radius, fc="white", ec=c, lw=1.3, zorder=4))
        a = ang[v]
        deg = np.degrees(a) % 360
        rot = deg if (deg <= 90 or deg >= 270) else deg - 180
        ha = "left" if (deg <= 90 or deg >= 270) else "right"
        ax.text(*(p * 1.09), v, rotation=rot, rotation_mode="anchor", ha=ha, va="center", fontsize=label_size,
                color="#222222", zorder=5)
    if show_group_arcs:
        for g in seen:
            angs = [ang[v] for v in nodes if groups[v] == g]
            th = np.linspace(min(angs) - 0.06, max(angs) + 0.06, 30)
            ax.plot(1.03 * radius * np.cos(th), 1.03 * radius * np.sin(th), color=group_colors[g], lw=3,
                    solid_capstyle="butt", zorder=1)
    ax.set_xlim(-1.62, 1.62); ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, loc="center")
    return pos


LAYOUT = {
    2: np.array([[0, 0], [1, 0]]),
    3: np.array([[0, 0], [1, 0], [0.5, 0.85]]),
    4: np.array([[0, 1], [1, 1], [0, 0], [1, 0]]),
}
LAYOUT4_CHAIN = np.array([[0, 0.5], [0.33, 0.5], [0.66, 0.5], [1.0, 0.5]])


def motif_glyph(ax, n, edges, color="#333333", ls="-", node_fc="white", lw=0.9):
    P = LAYOUT[n].astype(float)
    if n == 4 and edges in ([(0, 1), (1, 2), (2, 3)],):
        P = LAYOUT4_CHAIN
    if n == 4:  # ring order for 4-node motifs: 0 top-left,1 top-right,3 bottom-right,2 bottom-left
        P = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    es = set(edges)
    for a, b in edges:
        rad = 0.25 if (b, a) in es else 0.0
        ax.add_patch(FancyArrowPatch(P[a], P[b], arrowstyle="-|>", mutation_scale=6, color=color, lw=lw, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=5, shrinkB=5, zorder=2))
    for k, p in enumerate(P):
        ax.add_patch(Circle(p, 0.09, fc=node_fc, ec=color, lw=lw, zorder=3))
    ax.set_xlim(-0.25, 1.25); ax.set_ylim(-0.3, 1.25); ax.set_aspect("equal"); ax.axis("off")
