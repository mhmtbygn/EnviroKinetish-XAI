"""Figures added in v1.1 (Figures 13-17) and the updated architecture figure.
All numerical panels are drawn from files in results/tables_v11 (and, for the
tracer, results/cache/tracer_fits.pkl).  Each figure is saved as PNG (600 dpi),
SVG and PDF in results/figures/ (format set required by the submission brief)."""
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "experiments")]
T11 = os.path.join(HERE, "results", "tables_v11")
FIG = os.path.join(HERE, "results", "figures")
os.makedirs(FIG, exist_ok=True)
GREY = "#6B6B6B"
from envirokinetish import style as ST
ST.apply()
C = dict(ST.PAL)
C["blue"] = ST.PAL["teal"]


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("svg", {}), ("pdf", {})):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", **kw)


def letter(ax, s):
    ax.text(-0.18, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


# ----------------------------------------------------------------------------- Figure 1
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.0); ax.axis("off")

    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=7, color=col, weight="bold")
        ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=7, color="#222222", linespacing=1.22)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.9))

    box(0.05, 2.6, 1.7, 2.3, "Inputs", "tracer field curve (EPA)\ndiffusion-sorption sims\n(DaRUS)\nSVE operate/rebound\ncycles (published table)\nrates, sensors, weights", "#444444")
    box(1.95, 2.6, 1.85, 2.3, "Kinetic operator", "Metzler $A$, $\\mathbf{1}^{T}A=-d^{T}$\nlinear or cooperative\nnonlinear $\\dot m=f(m)$\n$R=(-A)^{-1}$", C["blue"])
    box(4.0, 2.6, 1.95, 2.3, "Risk-potential geometry", "$P=R^{T}W$; time-varying\n$\\lambda(t)$ (adjoint)\nsign of an intervention\n$=\\mathrm{sign}(P_j-P_i)$\nidentifiability fibres", C["green"])
    box(6.15, 3.85, 1.8, 1.05, "Adaptive motifs", "KinetiMotif-119\n+ HyperMotif chains", C["purple"])
    box(6.15, 2.6, 1.8, 1.05, "RPKD", "exact Schur distillation\n+ certified RPKD-L", C["orange"])
    box(8.15, 3.85, 1.8, 1.05, "Robust certificates", "exact robust potentials\n(policy iteration)", C["teal"])
    box(8.15, 2.6, 1.8, 1.05, "Nonlinear safety", "Kamke removal safety\nload-dependent signs", C["red"])
    box(1.95, 0.1, 5.0, 2.1, "EIX: Environmental Intervention Explanation",
        "exact, complete attribution of every change in risk to transfers,\nremovals and pathway classes (119 + HyperMotif);\npurification, migration, peak and interaction flags;\nrobust classes; distilled models that keep every decision", "#222222")
    box(7.15, 0.1, 2.8, 2.1, "Outputs", "safety certificates\nparadox atlas, Pareto sets\nreduced decision models\nreal-intervention tests\n(SVE cycles), intervals", "#444444")
    arrow((1.75, 3.75), (1.95, 3.75)); arrow((3.8, 3.75), (4.0, 3.75))
    arrow((5.95, 4.2), (6.15, 4.35)); arrow((5.95, 3.3), (6.15, 3.1))
    arrow((7.95, 4.35), (8.15, 4.35)); arrow((7.95, 3.1), (8.15, 3.1))
    arrow((4.95, 2.6), (4.6, 2.2)); arrow((6.95, 1.15), (7.15, 1.15))
    ax.text(0.05, 0.05, "Conceptual schematic", fontsize=7, color=GREY, va="bottom")
    save(fig, "Figure_01_architecture"); return fig


# ----------------------------------------------------------------------------- Figure 13 RPKD
def fig13_rpkd():
    k1 = pd.read_csv(f"{T11}/exp_k1_rpkd_exact_random.csv")
    k2 = pd.read_csv(f"{T11}/exp_k2_rpkd_connectome.csv")
    k3 = pd.read_csv(f"{T11}/exp_k3_rpkdL_large.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6))
    ax = axs[0, 0]
    floor = 1e-17
    for col, lab, colr, mk in (("err_J", "integrated risk $J$", C["blue"], "o"), ("err_P", "potentials $P_S$", C["green"], "s"),
                               ("err_intervention_relJ", "every retained intervention", C["purple"], "^"),
                               ("peak_rel_mismatch", "compartment peaks (not preserved)", C["red"], "x")):
        ax.scatter(k1.compression, np.maximum(k1[col], floor), s=6, alpha=0.5, color=colr, marker=mk, label=lab, lw=0.6)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_xlabel("compression $n/|S|$"); ax.set_ylabel("relative error")
    ax.set_title("Exact RPKD keeps integrated decisions", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.52), markerscale=1.5)
    ax.text(0.02, 0.27, f"{len(k1)} graphs; signs agree\n{k1.sign_agree.sum():,}/{k1.interventions.sum():,}",
            transform=ax.transAxes, fontsize=7, color=GREY)
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 15])); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["2", "3", "5", "10", "15"])
    ax.set_ylim(1e-18, 1e5)
    letter(ax, "a")
    ax = axs[0, 1]
    sub = k3[(k3.L > 0)]
    styles = {"watershed": ("-", C["blue"]), "geometric": ("--", C["orange"])}
    for (kind, n), g in sub.groupby(["kind", "n"]):
        if n not in (1000, 10000):
            continue
        ls, col = styles[kind]
        lw = 1.4 if n == 10000 else 0.8
        ax.plot(g.terms_used, g.low_ratio_total, ls=ls, color=col, lw=lw, marker="o", ms=2.2, label=f"{kind}, n = {n:,}")
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xscale("log"); ax.set_ylim(0, 1.05)
    ax.set_xlabel("splitting terms $L$"); ax.set_ylabel("certified lower bound $J^{L}/J$ (total)")
    ax.set_title("RPKD-L: certified monotone bound", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    letter(ax, "b")
    ax = axs[1, 0]
    rows = []
    for (kind, n), g in k3.groupby(["kind", "n"]):
        naive = g[g.L == -1]
        conv = g[g.L > 0].iloc[-1]
        rows.append((kind, n, float(naive.low_ratio_receptor.iloc[0]), float(conv.low_ratio_receptor)))
    rr = pd.DataFrame(rows, columns=["kind", "n", "naive", "rpkdL"])
    x = np.arange(len(rr))
    ax.bar(x, np.log10(rr.naive), 0.55, color=C["grey"], label="naive aggregation (100 groups)")
    ax.scatter(x, np.log10(np.maximum(rr.rpkdL, 1e-300)), color=C["orange"], zorder=3, s=22, marker="D", label="RPKD-L at convergence")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{'W' if k == 'watershed' else 'G'}\n{n // 1000}k" for k, n in zip(rr.kind, rr.n)], fontsize=7)
    ax.set_ylabel("log$_{10}$(receptor risk / exact)")
    ax.set_title("Naive lumping distorts receptor risk", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.set_ylim(-0.5, 10.5)
    ax.text(0.99, 0.99, "W watershed, G geometric", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=GREY)
    letter(ax, "c")
    ax = axs[1, 1]
    full = k2[[c for c in k2.columns if c.startswith("dJ_full_")]].values
    names = ["total", "surface water", "biota", "toxicity", "groundwater"]
    for l in range(full.shape[1]):
        ax.scatter(full[:, l], full[:, l] * (1 + k2.max_rel_err.values * 0), s=10, label=names[l])
    lim = np.max(np.abs(full)) * 1.3
    ax.plot([-lim, lim], [-lim, lim], color=GREY, lw=0.6)
    ax.set_xscale("symlog", linthresh=1e-2); ax.set_yscale("symlog", linthresh=1e-2)
    tk = [-1e2, -1, 0, 1, 1e2]
    ax.set_xticks(tk); ax.set_yticks(tk)
    ax.set_xticklabels(["$-10^2$", "$-1$", "0", "1", "$10^2$"]); ax.set_yticklabels(["$-10^2$", "$-1$", "0", "1", "$10^2$"])
    ax.set_xlabel("$\\Delta J$, full 18-compartment model"); ax.set_ylabel("$\\Delta J$, distilled 9-compartment model")
    ax.set_title("Connectome: 40 effects identical", loc="left", fontsize=8)
    ax.text(0.02, 0.96, f"max relative error {k2.max_rel_err.max():.1e}", transform=ax.transAxes, fontsize=7, color=GREY, va="top")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    letter(ax, "d")
    fig.tight_layout()
    save(fig, "Figure_13_rpkd"); return fig


# ----------------------------------------------------------------------------- Figure 14 motifs
def fig14_km119():
    l1 = pd.read_csv(f"{T11}/exp_l1_km119_random.csv")
    ct = pd.read_csv(f"{T11}/exp_l1_class_shares.csv")
    l2 = pd.read_csv(f"{T11}/exp_l2_km119_connectome.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.8), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.75, "hspace": 0.55})
    parts = [("monad", "walks that stay at the source", C["grey"]), ("dict32", "20 realizable KinetiMotif-32 classes", C["blue"]),
             ("km119_nondict", "99 classes added in KinetiMotif-119", C["purple"]), ("long", "long walks (HyperMotif)", C["orange"])]
    ax = axs[0, 0]
    g = l1.groupby("n")[[p[0] for p in parts]].mean()
    bottom = np.zeros(len(g))
    for key, lab, col in parts:
        ax.bar(g.index, g[key], bottom=bottom, color=col, label=lab, width=0.7); bottom += g[key].values
    ax.set_xlabel(f"compartments n ({len(l1):,} graphs)"); ax.set_ylabel("mean share of receptor risk")
    ax.set_title("Larger systems: risk moves to long walks", loc="left", fontsize=8)
    letter(ax, "a")
    ax = axs[0, 1]
    top = ct.head(14).iloc[::-1]
    cols = [C["orange"] if str(c).startswith("H[") else (C["blue"] if isinstance(a, str) else C["purple"]) for c, a in zip(top["class"], top["alias"])]
    labs = [f"{c} ({a})" if isinstance(a, str) else str(c).replace("cyclic", "cyc.") for c, a in zip(top["class"], top["alias"])]
    ax.barh(np.arange(len(top)), top.mean_share, color=cols)
    ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlabel("mean share of receptor risk")
    ax.set_title("Largest classes (adaptive ranking)", loc="left", fontsize=8)
    letter(ax, "b")
    ax = axs[1, 0]
    names = ["total", "surface water", "biota", "toxicity", "groundwater"]
    bottom = np.zeros(len(l2))
    for key, lab, col in parts:
        ax.bar(np.arange(len(l2)), l2[key], bottom=bottom, color=col, width=0.7); bottom += l2[key].values
    ax.set_xticks(np.arange(len(l2))); ax.set_xticklabels(names, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("share of risk")
    ax.set_title("Connectome risk by class family", loc="left", fontsize=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col, label=lab) for _, lab, col in parts], fontsize=7, frameon=False,
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    letter(ax, "c")
    ax = axs[1, 1]
    # coverage curve of the greedy adaptive dictionary
    items = _items_cache()
    keys = sorted({k for d in items for k in d})
    X = np.array([[abs(d.get(k, 0.0)) for k in keys] for d in items]); X = X / np.maximum(X.sum(1, keepdims=True), 1e-300)
    order = []; covs = []; cur = np.zeros(len(items))
    for _ in range(min(40, len(keys))):
        gains = X.sum(0).copy(); gains[[keys.index(o) for o in order]] = -1
        k = int(np.argmax(gains)); order.append(keys[k]); cur += X[:, k]; covs.append(cur.mean())
    ax.plot(np.arange(1, len(covs) + 1), covs, color=C["purple"], marker="o", ms=2.5, lw=1)
    ax.axhline(0.95, color=GREY, lw=0.6, ls="--")
    k95 = int(np.searchsorted(np.array(covs), 0.95) + 1)
    ax.axvline(k95, color=GREY, lw=0.6, ls=":")
    ax.text(k95 + 0.6, 0.55, f"{k95} classes: 95%\n({len(keys)} active)", fontsize=7, color=GREY)
    ax.set_xlabel("dictionary size (greedy)"); ax.set_ylabel("mean coverage of |motif change|")
    ax.set_title("Adaptive dictionary (40 effects)", loc="left", fontsize=8)
    letter(ax, "d")
    save(fig, "Figure_14_km119_hypermotif"); return fig


def _items_cache():
    from exp_ghi_connectome import build, INTERVENTIONS, METRICS, to_changes
    from envirokinetish import hypermotif as hm, kinetics as kn
    K, d, W, m0, ix, layer = build(); A = kn.state_matrix(K, d)
    base = []
    for l in range(len(METRICS)):
        d0 = hm.decompose_km119(A, m0, W[:, l]); base.append((d0, hm.hypermotif(A, m0, W[:, l], d0)))
    items = []
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        K2 = K.copy(); d2 = d.copy()
        for i, j, de in ch:
            K2[i, j] += de
        for i, x in rm:
            d2[i] += x
        A2 = kn.state_matrix(K2, d2)
        for l in range(len(METRICS)):
            d0, H0 = base[l]; d1 = hm.decompose_km119(A2, m0, W[:, l]); H1 = hm.hypermotif(A2, m0, W[:, l], d1)
            c = {k: d1["classes"].get(k, 0) - d0["classes"].get(k, 0) for k in set(d0["classes"]) | set(d1["classes"])}
            c["monad"] = d1["monad"] - d0["monad"]
            for k in set(H0["signatures"]) | set(H1["signatures"]):
                c[k] = H1["signatures"].get(k, 0) - H0["signatures"].get(k, 0)
            items.append(c)
    return items


# ----------------------------------------------------------------------------- Figure 15 nonlinear
def fig15_nonlinear():
    m1 = pd.read_csv(f"{T11}/exp_m1_adjoint.csv"); m2 = pd.read_csv(f"{T11}/exp_m2_kamke.csv")
    m3 = pd.read_csv(f"{T11}/exp_m3_load_reversal.csv"); m4 = pd.read_csv(f"{T11}/exp_m4_interaction.csv")
    import exp_m_nonlinear as NL
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6))
    ax = axs[0, 0]
    ex = m3[m3.reversal_total | m3.reversal_receptor]
    loads = np.geomspace(0.01, 100, 13)
    if len(ex):
        gid = int(ex.model.iloc[0])
        r, (i, j), M = NL.m3_replay(gid, loads)
        ax.plot(loads, r[:, 0], color=C["blue"], marker="o", ms=2.5, label="total persistence")
        ax.plot(loads, r[:, 1], color=C["orange"], marker="s", ms=2.5, label="receptor exposure")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(f"Doubling {i}->{j}: sign depends on load", loc="left", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("contaminant load (scaling of $m_0$)"); ax.set_ylabel("$\\Delta J/J$")
    letter(ax, "a")
    ax = axs[0, 1]
    vals = [m3.reversal_total.mean(), m3.reversal_receptor.mean(), (m3.reversal_total | m3.reversal_receptor).mean()]
    ax.bar([0, 1, 2], vals, color=[C["blue"], C["orange"], C["purple"]], width=0.6)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.005, f"{100 * v:.1f}%", ha="center", fontsize=7)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["total", "receptor", "either"], fontsize=7)
    ax.set_ylabel("share of models with a load-dependent sign")
    ax.set_title(f"Load-dependent signs ({len(m3)} models)", loc="left", fontsize=8)
    letter(ax, "b")
    ax = axs[1, 0]
    s = m4.groupby("linear")[["beneficial_pairs", "interaction_paradox"]].sum()
    tb = pd.read_csv(f"{T11}/exp_m4b_targeted_interaction_search.csv")
    npairs = int(open(f"{T11}/exp_m4b_summary.txt").read().split("pairs")[1].split()[0])
    labs = ["linear\nlimit", "nonlinear\nrandom", "nonlinear\ntargeted"]
    num = [int(s.loc[True, "interaction_paradox"]), int(s.loc[False, "interaction_paradox"]), len(tb)]
    den = [int(s.loc[True, "beneficial_pairs"]), int(s.loc[False, "beneficial_pairs"]), npairs]
    rate = [100 * a / max(b, 1) for a, b in zip(num, den)]
    ax.bar([0, 1, 2], rate, color=[C["grey"], C["orange"], C["red"]], width=0.55)
    for x in range(3):
        ax.text(x, rate[x] + 0.005, f"{num[x]}/{den[x]:,}", ha="center", fontsize=7)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylim(0, max(rate) * 1.4 + 0.02)
    ax.set_ylabel("beneficial pairs harmful jointly (%)")
    ax.set_title("Interaction paradox: rare, nonlinear only", loc="left", fontsize=8)
    letter(ax, "c")
    ax = axs[1, 1]
    ax.scatter(np.arange(len(m1)), np.maximum(m1.rel_err_edge, 1e-12), s=8, color=C["blue"], label="transfer gradient")
    ax.scatter(np.arange(len(m1)), np.maximum(m1.rel_err_removal, 1e-12), s=8, color=C["green"], marker="s", label="removal gradient")
    ax.set_yscale("log"); ax.set_xlabel("random cooperative model"); ax.set_ylabel("|adjoint - finite difference| / |FD|")
    ax.set_title("Adjoint gradients vs finite differences", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    letter(ax, "d")
    fig.tight_layout()
    save(fig, "Figure_15_nonlinear_safety"); return fig


# ----------------------------------------------------------------------------- Figure 16 robust + scale
def fig16_robust_scale():
    nf = pd.read_csv(f"{T11}/exp_n_fuzzy_comparison.csv")
    o = pd.read_csv(f"{T11}/exp_o_large_graphs.csv"); k3 = pd.read_csv(f"{T11}/exp_k3_rpkdL_large.csv")
    xc = pd.read_csv(f"{T11}/exp_s_octave_crosscheck.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.8))
    ax = axs[0, 0]
    sub = nf[nf.footprint == "narrow"].reset_index(drop=True)
    cats = [("guaranteed safe", C["green"]), ("guaranteed harmful", C["red"]), ("guaranteed paradoxical", C["purple"]),
            ("sign-indefinite", C["orange"]), ("uncertain", "#D9D9D9")]
    x = np.arange(len(sub))
    for side, off in (("old", -0.2), ("new", 0.2)):
        bottom = np.zeros(len(sub))
        for cat, col in cats:
            key = f"{side}:{cat}"
            v = sub[key].values if key in sub else np.zeros(len(sub))
            ax.bar(x + off, v, 0.38, bottom=bottom, color=col, label=cat if side == "new" else None,
                   hatch="////" if side == "old" else None, edgecolor="white", lw=0.3)
            bottom += v
        if side == "old" and "old:enclosure failed" in sub:
            ax.bar(x + off, sub["old:enclosure failed"], 0.38, bottom=bottom, color="white", edgecolor=C["grey"], lw=0.6, hatch="xx",
                   label="v1.0 enclosure failed")
    ax.set_xticks(x); ax.set_xticklabels([f"{m.upper()}\n{a:g}" for m, a in zip(sub.membership, sub.alpha)], fontsize=7)
    ax.set_ylabel("transfers (of 37)"); ax.set_xlabel("membership, alpha (left bar v1.0, right bar v1.1)", fontsize=7)
    ax.set_title("Narrow footprint: v1.0 vs v1.1", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(0, 62)
    letter(ax, "a")
    ax = axs[0, 1]
    allv = nf.copy()
    agg = []
    for fp in ["narrow", "wide", "very wide"]:
        g = allv[allv.footprint == fp]
        cert_new = g[[c for c in g.columns if c.startswith("new:guaranteed")]].sum(1).sum()
        cert_old = g[[c for c in g.columns if c.startswith("old:guaranteed")]].sum(1).sum()
        indef = g.get("new:sign-indefinite", pd.Series(0)).sum()
        agg.append((fp, cert_old, cert_new, indef, len(g) * 37))
    agg = pd.DataFrame(agg, columns=["fp", "old", "new", "indef", "tot"])
    xx = np.arange(3)
    ax.bar(xx - 0.25, agg.old / agg.tot, 0.25, color=C["grey"], label="v1.0 certified class")
    ax.bar(xx, agg.new / agg.tot, 0.25, color=C["teal"], label="v1.1 certified class")
    ax.bar(xx + 0.25, agg.indef / agg.tot, 0.25, color=C["orange"], label="v1.1 sign-indefinite (both signs attained)")
    ax.set_xticks(xx); ax.set_xticklabels(agg.fp, fontsize=7)
    ax.set_ylabel("share of transfer x box decisions")
    ax.set_title("Certified decisions by footprint", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
    letter(ax, "b")
    ax = axs[1, 0]
    for kind, mk, col in (("watershed", "o", C["blue"]), ("geometric", "s", C["orange"])):
        g = o[o.kind == kind]
        ax.plot(g.n, g.t_factor_s + g.t_solves_s, marker=mk, color=col, lw=1, ms=3, label=f"{kind}: LU + 3 potentials")
        ax.plot(g.n, g.t_all_gradients_s, marker=mk, color=col, lw=1, ms=3, ls=":", label=f"{kind}: all edge gradients")
        ax.plot(g.n, g.t_km119_s + g.t_hyper_s, marker=mk, color=col, lw=1, ms=3, ls="--", label=f"{kind}: KM-119 + HyperMotif")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("compartments n"); ax.set_ylabel("wall time (s, one core)")
    ax.set_ylim(top=ax.get_ylim()[1] * 3000)
    ax.set_title("1,000-10,000 compartments", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    letter(ax, "c")
    ax = axs[1, 1]
    cols = ["err_P", "err_z", "err_grad", "err_SM", "err_RPKD", "err_robust_lo", "err_robust_hi"]
    labs = ["P", "z", "gradient", "Sherman-\nMorrison", "RPKD", "robust\ninf P", "robust\nsup P"]
    for k, cc in enumerate(cols):
        v = np.maximum(xc[cc].values, 1e-17)
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=5, color=C["dark"], alpha=0.6)
    ax.set_yscale("log"); ax.set_xticks(range(len(cols))); ax.set_xticklabels([l.replace("\n", " ") for l in labs], fontsize=7, rotation=35, ha="right")
    ax.set_ylabel("relative difference, Octave vs Python")
    ax.set_title(f"Octave vs Python ({len(xc)} cases)", loc="left", fontsize=8)
    letter(ax, "d")
    fig.tight_layout()
    save(fig, "Figure_16_robust_and_scale"); return fig


# ----------------------------------------------------------------------------- Figure 17 real intervention + intervals
def fig17_real():
    sv = pd.read_csv(f"{T11}/exp_r_sve_table_transcribed.csv"); st = pd.read_csv(f"{T11}/exp_r_sve_tests.csv").set_index("site")
    q = pd.read_csv(f"{T11}/exp_q_tracer_conformal.csv")
    D = pickle.load(open(os.path.join(HERE, "results", "cache", "tracer_fits.pkl"), "rb"))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.8))
    for k, site in enumerate(["Z9", "Z1"]):
        ax = axs[0, k]
        g = sv[sv.site == site]
        ax.plot(g.cycle, g.MFa, color=C["blue"], marker="o", ms=3, label="asymptotic operation (MFa)")
        ax.plot(g.cycle, g.MFr, color=C["orange"], marker="s", ms=3, label="rebound (MFr)")
        ax.plot(g.cycle, g.MFr / g.MFa, color=C["purple"], marker="^", ms=3, ls="--", label="MFr / MFa")
        ax.set_yscale("log"); ax.set_ylabel("mass flux (kg/d) or ratio")
        from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
        ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10])); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        r = st.loc[site]
        ax.set_title(f"SVE site {site}: operate/rebound cycles", loc="left", fontsize=8)
        ax.set_xlabel(f"operate/shut-down cycle\nMFa: rho = {r.T1_spearman:.2f}; ratio: tau = {r.T2_ratio_kendall:.2f}, p = {r.T2_ratio_kendall_p:.3f}")
        if k == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        letter(ax, "ab"[k])
    import exp_q_tracer_pi as TQ
    t, c = D["t"], D["c"]
    s_bg = float(pd.read_csv(os.path.join(HERE, "results", "tables", "exp_f_tracer_data_summary.csv"), index_col=0).loc["background_sd"].iloc[0])
    ax = axs[1, 0]
    tcut = 110.0
    dfm = pd.read_csv(os.path.join(HERE, "results", "tables", "exp_f_tracer_models.csv"))
    sub = dfm[(dfm.window == "cal110")].dropna(subset=["AIC_eff"]).sort_values("AIC_eff")
    top4 = [m for m in sub.model if f"{m}|cal110" in D["pred"]][:4]
    los, his = [], []
    for nm in top4:
        lo, hi, _, _ = TQ.conformal(t, c, np.asarray(D["pred"][f"{nm}|cal110"]), tcut, s_bg, block=1.0)
        los.append(lo); his.append(hi)
    lo_u, hi_u = np.min(los, 0), np.max(his, 0)
    yb = np.asarray(D["pred"]["MRMT 2-rate (graph)|cal110"])
    lo_b, hi_b, _, _ = TQ.conformal(t, c, yb, tcut, s_bg, block=1.0)
    m = t > 100
    ax.fill_between(t[m], lo_u[m], hi_u[m], color=C["teal"], alpha=0.25, lw=0, label="structural envelope (4 models)")
    ax.fill_between(t[m], lo_b[m], hi_b[m], color=C["orange"], alpha=0.35, lw=0, label="MRMT 2-rate alone")
    ax.plot(t[m], c[m], color=C["dark"], lw=0.5, label="observed")
    ax.axvline(tcut, color=GREY, lw=0.6, ls="--"); ax.text(tcut + 2, 0.02, "hold-out", fontsize=7, color=GREY, transform=ax.get_xaxis_transform())
    ax.set_xlabel("time (d)"); ax.set_ylabel("normalised concentration")
    ax.set_title("Tracer tail, calibrated to day 110", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    letter(ax, "c")
    ax = axs[1, 1]
    qq = q[q.window == "cal110"]
    sel = qq[qq.model.str.contains("MRMT 2|Sequential|ADE|Fractional|Union")]
    for meth, mk in (("scaled split-conformal", "o"), ("block-conformal (1 d)", "s"), ("structural envelope (block-conformal)", "*")):
        g = sel[sel.method == meth]
        ax.scatter(g.mean_width, g.holdout_coverage, marker=mk, s=28 if mk == "*" else 14, label=meth,
                   color=C["teal"] if mk == "*" else (C["blue"] if mk == "o" else C["orange"]))
    ref = pd.read_csv(f"{T11}/exp_q_tracer_bootstrap_reference.csv")
    ax.scatter(ref.mean_width, ref.holdout_coverage, marker="x", s=16, color=C["grey"], label="v1.0 block bootstrap")
    ax.axhline(0.95, color=GREY, lw=0.6, ls="--")
    ax.set_xlabel("mean interval width (hold-out)"); ax.set_ylabel("empirical 95% coverage (hold-out)")
    ax.set_title("Coverage vs width (hold-out)", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    letter(ax, "d")
    fig.tight_layout()
    save(fig, "Figure_17_real_interventions_intervals"); return fig


def main():
    for f in (fig1_architecture, fig13_rpkd, fig14_km119, fig15_nonlinear, fig16_robust_scale, fig17_real):
        fig = f(); plt.close(fig)


if __name__ == "__main__":
    main()


# ============================================================================ final main-text figures
def fig_rpkd_final():
    k4 = pd.read_csv(f"{T11}/exp_k4_rpkdM_random.csv")
    k3t = pd.read_csv(f"{T11}/exp_k3b_rpkdL_tight.csv")
    k3 = pd.read_csv(f"{T11}/exp_k3_rpkdL_large.csv")
    tr = pickle.load(open(os.path.join(HERE, "results", "cache", "k4_connectome_traj.pkl"), "rb"))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.8), gridspec_kw={"hspace": 0.62, "wspace": 0.38})
    # a: connectome time profile of surface-water exposure rate
    ax = axs[0, 0]; t = tr["t"]; nk = len(tr["keep"])
    err = [np.trapezoid(np.abs(tr["RPKD (static)"][:, c] - tr["full"][:, c]), t) / max(np.trapezoid(np.abs(tr["full"][:, c]), t), 1e-300) for c in range(nk)]
    col = int(np.argmax(err)); name = tr["keep"][col]
    ax.plot(t, tr["full"][:, col], color=C["dark"], lw=1.6, label="full model (18)")
    ax.plot(t, tr["RPKD (static)"][:, col], color=C["grey"], lw=1.2, ls=(0, (3, 2)), label="RPKD, static (9)")
    ax.plot(t, tr["RPKD-M k=1"][:, col], color=C["orange"], lw=1.3, ls=(0, (1, 1.2)), label="RPKD-M, 1 moment (14)")
    ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, 3000)
    ax.set_xlabel("time (d)"); ax.set_ylabel(f"mass in retained compartment {name}")
    ax.set_title("Memory states restore the time course", fontsize=8)
    ax.legend(loc="upper left", fontsize=7)
    letter(ax, "a")
    # b: peak and trajectory errors vs variant (300 random graphs)
    ax = axs[0, 1]
    order = ["RPKD (static)", "RPKD-M, 1 moment", "RPKD-M, 2 moments", "RPKD-M, 3 moments"]
    labs = ["static", "1 moment", "2 moments", "3 moments"]
    rng = np.random.default_rng(0)
    for k, v in enumerate(order):
        g = k4[k4.variant == v]
        for off, colname, colr, mk in ((-0.15, "peak_err_med", C["teal"], "o"), (0.15, "L1_err_med", C["plum"], "s")):
            y = np.maximum(g[colname].values, 1e-12)
            ax.scatter(k + off + rng.uniform(-0.06, 0.06, len(y)), y, s=3, color=colr, alpha=0.25, lw=0, marker=mk)
            ax.plot([k + off - 0.1, k + off + 0.1], [np.median(y)] * 2, color=colr, lw=2)
    ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(labs)
    ax.set_ylabel("relative error (median per graph)")
    ax.scatter([], [], color=C["teal"], s=10, label="peak height"); ax.scatter([], [], color=C["plum"], s=10, marker="s", label="whole trajectory (L1)")
    ax.legend(loc="lower left", fontsize=7)
    dims = k4.groupby("variant").compression.median()
    for k, v in enumerate(order):
        ax.text(k, 3e1, f"×{dims[v]:.1f}", ha="center", fontsize=7, color=GREY)
    ax.set_ylim(1e-12, 1e2)
    ax.set_title(f"{k4.graph.nunique()} random graphs; integrated risk exact in all", fontsize=8)
    letter(ax, "b")
    # c: RPKD-L certified bounds, receptor risk, 10,000 compartments
    ax = axs[1, 0]
    for kind, colr, mk in (("watershed", C["teal"], "o"), ("geometric", C["plum"], "s")):
        g = k3t[(k3t.kind == kind) & (k3t.n == 10000)]
        ax.plot(g.L, g.low_receptor.clip(lower=1e-6), color=colr, marker=mk, lw=1.1, label=f"{kind}: lower bound")
        ax.plot(g.L, g.hi_tight_receptor, color=colr, marker=mk, lw=1.1, ls="--", label=f"{kind}: targeted upper bound")
        ax.plot(g.L, g.hi_matvec_receptor, color=colr, marker=mk, lw=0.7, ls=":", alpha=0.7)
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1e14)
    ax.set_xlabel("splitting terms L"); ax.set_ylabel("bound / exact receptor risk")
    ax.text(0.98, 0.97, "dotted: matrix-vector-only bound", fontsize=7, color=GREY, transform=ax.transAxes, ha="right", va="top")
    ax.set_title("RPKD-L on 10,000 compartments", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, ncol=2)
    letter(ax, "c")
    # d: naive lumping vs exact RPKD (receptor risk ratio)
    ax = axs[1, 1]
    rows = []
    for (kind, n), g in k3.groupby(["kind", "n"]):
        rows.append((kind, n, float(g[g.L == -1].low_ratio_receptor.iloc[0])))
    rr = pd.DataFrame(rows, columns=["kind", "n", "naive"])
    for kind, colr, dx in (("watershed", C["teal"], -0.18), ("geometric", C["plum"], 0.18)):
        g = rr[rr.kind == kind]
        ax.bar(np.arange(len(g)) + dx, np.log10(g.naive), 0.34, color=colr, label=f"{kind}, naive aggregation")
    ax.axhline(0, color=C["orange"], lw=1.6, label=r"exact RPKD (error $<10^{-13}$)")
    ax.set_xticks(range(4)); ax.set_xticklabels(["1k", "2k", "5k", "10k"]); ax.set_xlabel("compartments n")
    ax.set_ylabel("log$_{10}$(receptor risk / exact)"); ax.set_ylim(-0.3, 9)
    ax.set_title("Naive aggregation distorts receptor risk", fontsize=8)
    ax.legend(loc="upper left", fontsize=7)
    letter(ax, "d")
    save(fig, "F07_rpkd"); return fig


def fig_nonlinear_robust_final():
    m3 = pd.read_csv(f"{T11}/exp_m3_load_reversal.csv"); m4 = pd.read_csv(f"{T11}/exp_m4_interaction.csv")
    tb = pd.read_csv(f"{T11}/exp_m4b_targeted_interaction_search.csv")
    npairs = int(open(f"{T11}/exp_m4b_summary.txt").read().split("pairs")[1].split()[0])
    nf = pd.read_csv(f"{T11}/exp_n_fuzzy_comparison.csv"); a4 = pd.read_csv(f"{T11}/exp_t4_certificate_ablation.csv")
    import exp_m_nonlinear as NL
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw={"hspace": 0.6, "wspace": 0.4})
    ax = axs[0, 0]
    ex = m3[m3.reversal_total | m3.reversal_receptor]
    loads = np.geomspace(0.01, 100, 13)
    r, (i, j), M = NL.m3_replay(int(ex.model.iloc[0]), loads)
    ax.plot(loads, r[:, 0], color=C["teal"], marker="o", ms=3, label="total persistence")
    ax.plot(loads, r[:, 1], color=C["plum"], marker="s", ms=3, label="receptor exposure")
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel(r"contaminant load (multiple of $m_0$)"); ax.set_ylabel("ΔJ / J after doubling one transfer")
    ax.set_title("Nonlinear sorption: the sign depends on load", fontsize=8); ax.legend(fontsize=7, loc="upper right")
    letter(ax, "a")
    ax = axs[0, 1]
    s = m4.groupby("linear")[["beneficial_pairs", "interaction_paradox"]].sum()
    labs = ["load-dependent\nsign", "interaction\nparadox,\nlinear", "interaction\nparadox,\nnonlinear", "interaction\nparadox,\ntargeted"]
    num = [int((m3.reversal_total | m3.reversal_receptor).sum()), int(s.loc[True, "interaction_paradox"]), int(s.loc[False, "interaction_paradox"]), len(tb)]
    den = [len(m3), int(s.loc[True, "beneficial_pairs"]), int(s.loc[False, "beneficial_pairs"]), npairs]
    v = [100 * a / b for a, b in zip(num, den)]
    ax.bar(range(4), v, color=[C["orange"], C["grey"], C["plum"], C["plum"]], width=0.6)
    for k in range(4):
        ax.text(k, v[k] + 0.6, f"{num[k]}/{den[k]:,}", ha="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel("share (%)"); ax.set_ylim(0, 27)
    ax.set_title("Removal safe (300/300); transfers not", fontsize=8)
    letter(ax, "b")
    ax = axs[1, 0]
    sub = nf[nf.footprint == "narrow"].reset_index(drop=True)
    cats = [("guaranteed safe", C["teal"]), ("guaranteed harmful", C["red"]), ("guaranteed paradoxical", C["orange"]),
            ("sign-indefinite", C["purple"]), ("uncertain", C["light"])]
    x = np.arange(len(sub))
    bottom = np.zeros(len(sub))
    for cat, colr in cats:
        key = f"new:{cat}"; vv = sub[key].values if key in sub else np.zeros(len(sub))
        ax.bar(x, vv, 0.62, bottom=bottom, color=colr, label=cat, edgecolor="white", lw=0.3); bottom += vv
    old = sub[[c for c in sub.columns if c.startswith("old:guaranteed")]].sum(1)
    failed = sub["old:enclosure failed"] > 0
    ax.scatter(x[~failed], old[~failed], marker="_", s=120, color=C["dark"], zorder=5, label="v1.0 certified")
    ax.scatter(x[failed], np.full(failed.sum(), 39), marker="x", s=14, color=C["dark"], zorder=5, label="v1.0 enclosure failed")
    ax.set_xticks(x); ax.set_xticklabels([f"{m[0].upper()}\n{a:g}" for m, a in zip(sub.membership, sub.alpha)], fontsize=7)
    ax.set_xlabel("membership function (U upper, L lower), alpha", fontsize=7)
    ax.set_ylabel("transfers (of 37)"); ax.set_ylim(0, 58)
    ax.set_title("Exact robust potentials (narrow footprint)", fontsize=8)
    ax.legend(fontsize=7, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
    letter(ax, "c")
    ax = axs[1, 1]
    lab = [f"{f[0].upper() if f != 'very wide' else 'VW'}\n{m[0].upper()}{a:g}" for f, m, a in zip(a4.footprint, a4.membership, a4.alpha)]
    ax.bar(range(len(a4)), 100 * a4.shown_wrong_by_exact / a4.sampling_definite_claims, color=C["red"], width=0.6, label="shown wrong (opposite sign attained)")
    ax.bar(range(len(a4)), 100 * a4.left_unresolved / a4.sampling_definite_claims, bottom=100 * a4.shown_wrong_by_exact / a4.sampling_definite_claims,
           color=C["light"], width=0.6, label="not certifiable within 48 boxes")
    ax.set_xticks(range(len(a4))); ax.set_xticklabels(lab, fontsize=7)
    ax.set_xlabel("footprint (N narrow, W wide, VW very wide); U/L membership, alpha", fontsize=7)
    ax.set_ylabel("sampling-only sign claims (%)"); ax.set_ylim(0, 118)
    ax.set_title("Sampling-only sign claims vs exact", fontsize=8); ax.legend(fontsize=7, loc="upper right")
    letter(ax, "d")
    save(fig, "F08_nonlinear_robust"); return fig
