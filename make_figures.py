"""Figure generation (all numerical panels are drawn from files in results/tables).
Each figure is saved as PNG (600 dpi), SVG and PDF in results/figures/."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "experiments")]
from envirokinetish import motifs as mt  # noqa: E402
from envirokinetish import plotting as pl  # noqa: E402
from envirokinetish import style as ST  # noqa: E402
ST.apply()

TAB = os.environ.get("EKX_TABLES", os.path.join(HERE, "results", "tables"))
FIG = os.environ.get("EKX_FIGS", os.path.join(HERE, "results", "figures"))
os.makedirs(FIG, exist_ok=True)
GREY = "#6B6B6B"


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("svg", {}), ("pdf", {})):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", **kw)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")

    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=7, color=col, weight="bold")
        ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=6.5, color="#2B2B2B", linespacing=1.25)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.9))

    box(0.05, 2.35, 1.75, 2.15, "Inputs", "field tracer curves\n(EPA, Hagerstown)\ndiffusion-sorption\nsimulations (DaRUS)\nrate constants,\nsensors, risk weights", "#444444")
    box(2.05, 2.35, 1.9, 2.15, "Connectome", "multilayer digraph\nL1-L5 mass transfer\nL6 interventions\nL7 sensors (C)\nL8 risk weights (W)", pl.GROUP_COLORS["Water"])
    box(4.2, 2.35, 1.9, 2.15, "Kinetic operator", "Metzler $A$, $\\mathbf{1}^{T}A=-d^{T}$\n$R=(-A)^{-1}$\n$P=R^{T}W$\nmemory kernel $H(t)$", pl.GROUP_COLORS["Groundwater"])
    box(6.35, 3.5, 1.75, 1.0, "Motif risk", "walk-support classes\n32 + 214-class library", pl.GROUP_COLORS["Biota"])
    box(6.35, 2.35, 1.75, 1.0, "Interventions", "Sherman-Morrison,\nWoodbury, $\\Psi_{ef}$", pl.GROUP_COLORS["Soil"])
    box(8.25, 3.5, 1.7, 1.0, "Fuzzy bounds", "M-matrix enclosures\nrobust classes", pl.GROUP_COLORS["Atmosphere"])
    box(8.25, 2.35, 1.7, 1.0, "Identifiability", "equivalence classes,\nintervention sign", pl.GROUP_COLORS["Daughter"])
    box(2.05, 0.1, 5.0, 1.75, "EIX: Environmental Intervention Explanation",
        "exact, complete attribution of every change in risk\nto transfers, removals and pathway (motif) classes;\npurification, migration and peak paradox flags; templates", "#2B2B2B")
    box(7.35, 0.1, 2.6, 1.75, "Outputs", "safety certificate\nparadox atlas\nPareto intervention sets\nfeatures (512 / 1008)", "#444444")
    arrow((1.8, 3.4), (2.05, 3.4)); arrow((3.95, 3.4), (4.2, 3.4))
    arrow((6.1, 3.7), (6.35, 4.0)); arrow((6.1, 3.0), (6.35, 2.85))
    arrow((8.1, 4.0), (8.25, 4.0)); arrow((8.1, 2.85), (8.25, 2.85))
    arrow((5.15, 2.35), (4.6, 1.85)); arrow((7.05, 0.97), (7.35, 0.97))
    ax.text(0.05, 0.05, "Conceptual schematic", fontsize=6.5, color=GREY, va="bottom")
    save(fig, "Figure_01_architecture"); return fig


def fig2_motifs():
    dic = pd.read_csv(os.path.join(TAB, "kinetimotif32_dictionary.csv"))
    real = dict(zip(dic.motif, dic.walk_realizable))
    fig, axes = plt.subplots(4, 8, figsize=(7.2, 4.6))
    for ax, (mid, (name, n, e)) in zip(axes.ravel(), mt.MOTIFS.items()):
        ok = real[mid]
        pl.motif_glyph(ax, n, e, color="#2B2B2B" if ok else "#9A9A9A", ls="-" if ok else (0, (2, 1.5)))
        nm2 = name.replace(" ", "\n", 1) if len(name) > 10 else name
        ax.set_title(f"{mid}\n{nm2}", fontsize=6, color="#2B2B2B" if ok else GREY, pad=1, linespacing=1.0)
    fig.text(0.5, -0.01, "Solid: walk-realizable (carries walk-support risk).  Grey dashed: no single walk can traverse "
             "all arcs, so its walk-support risk share is identically zero.", ha="center", fontsize=7, color="#2B2B2B")
    fig.subplots_adjust(wspace=0.12, hspace=0.95)
    save(fig, "Figure_02_kinetimotif32"); return fig


# ----------------------------------------------------------------------------- Figure 4
def _two_comp(a, b, d1, d2, t, x0=0.0, y0=1.0):
    from envirokinetish import kinetics as kn
    A = kn.state_matrix(np.array([[0, a], [b, 0]]), np.array([d1, d2]))
    return kn.simulate(A, np.array([x0, y0]), t)


def fig4_paradox_atlas():
    from envirokinetish import kinetics as kn
    from envirokinetish import paradox as px
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    # a: P1 sign map in (d1, d2)
    ax = axs[0, 0]
    a, b = 0.3, 0.2
    d1 = np.logspace(-3, 0, 200); d2 = np.logspace(-3, 0, 200)
    D1, D2 = np.meshgrid(d1, d2)
    _, _, _, dE, dT = px.two_compartment(a, b, D1, D2)
    ax.contourf(D1, D2, np.sign(dT), levels=[-2, 0, 2], colors=[pl.SAFE, "#F6DDB8"], alpha=0.85)
    ax.plot(d1, d1, color="#2B2B2B", lw=0.8)
    m4 = d1 * 0.25 >= 1e-3
    ax.plot(d1[m4], d1[m4] * 0.25, color="#2B2B2B", lw=0.8, ls="--")
    ax.set_ylim(1e-3, 1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("removal in x, $d_1$ (d$^{-1}$)"); ax.set_ylabel("removal in y, $d_2$ (d$^{-1}$)")
    ax.text(0.97, 0.03, "P1 region:\nrelease lowers T,\nraises exposure in x", transform=ax.transAxes, fontsize=6.5, color="white", ha="right", va="bottom")
    ax.text(0.06, 0.88, "no paradox", transform=ax.transAxes, fontsize=6.5)
    ax.set_title("Purification (P1)")
    # b: P2 resurrection, 4-compartment acyclic example (real spectrum)
    ax = axs[0, 1]
    K = np.zeros((4, 4)); K[0, 1] = 1.0; K[0, 2] = 3.0; K[2, 3] = 0.02; K[3, 1] = 0.02
    d = np.array([0.0, 3.0, 0.0, 0.0])
    A = kn.state_matrix(K, d); t = np.linspace(0, 150, 3001)
    M = kn.simulate(A, np.array([1.0, 0, 0, 0]), t)
    x = M[:, 1]
    chg = np.where(np.diff(np.sign(np.diff(x))) != 0)[0] + 1
    ipk, itr, i2 = chg[0], chg[1], chg[2]
    tau = np.sqrt(x[itr] * x[i2])
    ax.plot(t, x, color="#2B2B2B", lw=1.2)
    ax.axhline(tau, color=pl.HARM, lw=0.9, ls="--")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 0.3)
    ax.text(125, tau * 0.55, "threshold", color=pl.HARM, fontsize=6.5, ha="center")
    ax.annotate("rebound", (t[i2], x[i2]), (t[i2] + 25, x[i2] * 6), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    ax.set_xlabel("time (d)"); ax.set_ylabel("receptor mass")
    ax.set_title("Resurrection (P2), n = 4")
    # c: P3 risk migration (connectome interventions)
    ax = axs[0, 2]
    idf = pd.read_csv(os.path.join(TAB, "exp_i_interventions.csv"))
    mets = ["Surface-water exposure", "Biota exposure", "Toxicity-weighted burden", "Groundwater exposure"]
    sel = idf[idf.intervention.str.startswith(("I2", "I3", "I4"))]
    xs = np.arange(len(mets)); wdt = 0.26
    marks = ["o", "s", "^"]
    for k, (_, r) in enumerate(sel.iterrows()):
        vals = [100 * r[f"rel_{m}"] for m in mets]
        ax.bar(xs + (k - 1) * wdt, vals, wdt, color=["#2A8DB5", "#F0961C", "#9C2A6B"][k], edgecolor="#2B2B2B", lw=0.4,
               hatch=["", "///", "..."][k], label=r.intervention.split(" (")[0])
    ax.axhline(0, color="#2B2B2B", lw=0.6)
    ax.set_xticks(xs, ["water", "biota", "toxicity", "ground-\nwater"])
    ax.set_ylabel("change in risk (%)"); ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("Risk migration (P3)")
    # d: P4 peak-persistence (two-compartment, release strengthened, d1 > d2)
    ax = axs[1, 0]
    t = np.linspace(0, 60, 1201)
    a, b, d1, d2 = 0.3, 0.05, 0.4, 0.02
    M0 = _two_comp(a, b, d1, d2, t); M1 = _two_comp(a, 4 * b, d1, d2, t)
    T0 = np.trapezoid(M0.sum(1), t); T1 = np.trapezoid(M1.sum(1), t)
    ax.plot(t, M0[:, 0], color="#2B2B2B", lw=1.2, label=f"baseline (T = {T0:.0f} d)")
    ax.plot(t, M1[:, 0], color=pl.HARM, lw=1.2, ls="--", label=f"release x4 (T = {T1:.0f} d)")
    ax.set_xlabel("time (d)"); ax.set_ylabel("mass in x")
    ax.legend(frameon=False, fontsize=6.5); ax.set_title("Peak-persistence (P4)")
    # e: P5 hidden reservoir equivalence (from experiment E data generated analytically)
    ax = axs[1, 1]
    u, v, z = 0.5, 0.3, 0.06
    t = np.linspace(0, 80, 801)
    for k, aa in enumerate(np.linspace(z / v, u, 4)):
        bb = z / aa; M = _two_comp(aa, bb, u - aa, v - bb, t, 1.0, 0.0)
        ax.plot(t, M[:, 1], lw=1.0, color=plt.cm.cividis(k / 3), label=f"a = {aa:.2f}")
        if k == 0:
            ax.plot(t, M[:, 0], color="#2B2B2B", lw=1.6, label="observed x (all)")
    ax.set_xlabel("time (d)"); ax.set_ylabel("mass")
    ax.legend(frameon=False, fontsize=6, loc="center right"); ax.set_title("Hidden reservoir (P5)")
    # f: P6 impossibility (joint effect of individually beneficial pairs)
    ax = axs[1, 2]
    rng = np.random.default_rng(4)
    S, Jt = [], []
    while len(S) < 600:
        n = int(rng.integers(3, 8))
        K, d, A = px.random_model(rng, n, 0.5)
        m0 = np.zeros(n); m0[rng.integers(n)] = 1
        E = kn.edge_list(K)
        if len(E) < 2:
            continue
        e, f = [E[i] for i in rng.choice(len(E), 2, replace=False)]
        Jf = lambda x, y: float(np.ones(n) @ kn.resolvent(kn.state_matrix(K + x * K[e] * np.eye(n)[e[0]][:, None] * np.eye(n)[e[1]][None, :]
                                                                            + y * K[f] * np.eye(n)[f[0]][:, None] * np.eye(n)[f[1]][None, :], d)) @ m0)
        J0, Je, Jf_, Jef = Jf(0, 0), Jf(1, 0), Jf(0, 1), Jf(1, 1)
        if Je < J0 * (1 - 1e-9) and Jf_ < J0 * (1 - 1e-9):
            S.append((Je - J0 + Jf_ - J0) / J0); Jt.append((Jef - J0) / J0)
    S, Jt = np.array(S), np.array(Jt)
    ax.scatter(100 * S, 100 * Jt, s=5, color="#2A8DB5", alpha=0.5, lw=0)
    lim = [min(S.min(), Jt.min()) * 100 * 1.05, 2]
    ax.plot(lim, lim, color=GREY, lw=0.7, ls=":")
    ax.axhline(0, color="#2B2B2B", lw=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim[0], 4)
    ax.set_xlabel("sum of single effects (%)"); ax.set_ylabel("joint effect (%)")
    ax.text(0.96, 0.06, f"{len(S)} beneficial pairs;\njoint effect > 0: {int((Jt > 0).sum())}", transform=ax.transAxes, fontsize=6.5, ha="right")
    ax.set_title("Interaction (P6) excluded")
    for ax, L in zip(axs.ravel(), "abcdef"):
        ax.text(-0.22, 1.05, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout()
    save(fig, "Figure_04_paradox_atlas"); return fig, (len(S), int((Jt > 0).sum()), float(x[ipk]), float(x[itr]), float(x[i2]), float(tau))


# ----------------------------------------------------------------------------- Figure 9
def fig9_critical():
    from envirokinetish import kinetics as kn
    from envirokinetish import paradox as px
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
    # a: Arrhenius sign reversal of dT/db
    ax = axs[0]
    Rg = 8.314; T = np.linspace(275, 315, 300)
    A1, E1, A2, E2 = 2.0e8, 60e3, 2.0e2, 25e3      # illustrative degradation parameters
    d1 = A1 * np.exp(-E1 / (Rg * T)); d2 = A2 * np.exp(-E2 / (Rg * T))
    a, b = 0.3, 0.2
    _, _, _, _, dT = px.two_compartment(a, b, d1, d2)
    Tstar = (E1 - E2) / (Rg * np.log(A1 / A2))
    ax.plot(T - 273.15, dT / np.max(np.abs(dT)), color="#2B2B2B", lw=1.2)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(Tstar - 273.15, color=pl.HARM, lw=0.9, ls="--")
    ax.set_xlabel("temperature (°C)"); ax.set_ylabel(r"$\partial T/\partial b$ (scaled)")
    ax.set_title(f"Sign reversal at {Tstar - 273.15:.1f} °C")
    # b: singular limit of an edge deletion
    ax = axs[1]
    K = np.zeros((3, 3)); K[0, 1] = 0.4; K[1, 0] = 0.3; K[1, 2] = 0.2; K[2, 1] = 0.05
    d = np.array([0.0, 0.0, 0.02])
    A = kn.state_matrix(K, d)
    m0 = np.array([1.0, 0, 0])
    fr = np.linspace(-0.999, 1.0, 400)
    vals, dens = [], []
    for f in fr:
        dJ, den = kn.finite_edge_change(A, m0, np.ones(3), 1, 2, f * K[1, 2])
        vals.append(dJ); dens.append(den)
    ax.plot(1 + fr, np.array(vals), color="#2B2B2B", lw=1.2)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel(r"$k_{12}$ / baseline"); ax.set_ylabel(r"$\Delta T$ (d)")
    ax.set_title("Trap: singular limit")
    # c: near-critical persistence as rho(Q) -> 1 (reciprocal motif)
    ax = axs[2]
    dd = np.logspace(-4, 0, 200); rho, T2 = [], []
    for x in dd:
        A = kn.state_matrix(np.array([[0, 1.0], [0.5, 0]]), np.array([0.0, x]))
        B, h = kn.decompose(A); Q = B / h[None, :]
        rho.append(np.max(np.abs(np.linalg.eigvals(Q)))); T2.append(np.ones(2) @ kn.resolvent(A) @ np.array([1.0, 0]))
    rho = np.array(rho); T2 = np.array(T2)
    ax.loglog(1 - rho, T2, color="#2B2B2B", lw=1.2)
    ax.set_xlabel(r"$1-\rho(Q)$"); ax.set_ylabel("persistence T (d)")
    ax.set_title(r"$T \propto (1-\rho)^{-1}$")
    # d: paradox frequency versus graph size (Experiment D)
    ax = axs[3]
    byn = pd.read_csv(os.path.join(TAB, "exp_d_by_n.csv"))
    for col, mk, lab in (("P1", "o", "P1"), ("P3", "s", "P3"), ("P4", "^", "P4")):
        ax.plot(byn.n, 100 * byn[col], marker=mk, ms=3.5, lw=1.0, color="#2B2B2B" if col == "P1" else ("#2A8DB5" if col == "P3" else "#F0961C"), label=lab)
    ax.set_xlabel("compartments n"); ax.set_ylabel("edge interventions (%)")
    ax.legend(frameon=False, fontsize=6.5); ax.set_title("Paradox frequency")
    for ax, L in zip(axs, "abcd"):
        ax.text(-0.38, 1.12, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "Figure_05_critical_maps"); return fig, Tstar


# ----------------------------------------------------------------------------- Figure 10
def fig10_identifiability():
    from envirokinetish import identifiability as idf
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    u, v, z = 0.5, 0.3, 0.06
    t = np.linspace(0, 80, 801)
    reps = np.linspace(z / v, u, 5)
    for k, aa in enumerate(reps):
        bb = z / aa; M = _two_comp(aa, bb, u - aa, v - bb, t, 1.0, 0.0)
        axs[0].plot(t, M[:, 0], lw=2.2 - 0.35 * k, color=plt.cm.cividis(k / 4))
        axs[1].plot(t, M[:, 1], lw=1.1, color=plt.cm.cividis(k / 4), label=f"a={aa:.2f}")
    axs[0].set_title("Observed x: identical"); axs[0].set_xlabel("time (d)"); axs[0].set_ylabel("mass in x")
    axs[1].set_title("Hidden y: differs"); axs[1].set_xlabel("time (d)"); axs[1].set_ylabel("mass in y")
    axs[1].legend(frameon=False, fontsize=6)
    cls = idf.equivalence_class_2c(u, v, z, 400)
    ax = axs[2]
    ax.plot(cls["a"], cls["dT_db"], color="#2B2B2B", lw=1.2, label=r"$\partial T/\partial b$ (total)")
    ax.plot(cls["a"], cls["dE_db"], color="#2A8DB5", lw=1.2, ls="--", label=r"$\partial E/\partial b$ (observed)")
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(idf.sign_root_2c(u, v, z), color=pl.HARM, lw=0.8, ls=":")
    ax.set_xlabel("hidden parameter a (fiber)"); ax.set_ylabel("sensitivity")
    ax.legend(frameon=False, fontsize=6, loc="upper left"); ax.set_title("Same data,\nopposite advice")
    ax = axs[3]
    tc = pd.read_csv(os.path.join(TAB, "exp_e_three_chain_fiber.csv"))
    for k, (s, lab) in enumerate((("[0]", "sensor 0"), ("[0, 2]", "sensors 0, 2"))):
        y = tc[tc.sensors == s].dT_dk21.values
        xj = k + np.random.default_rng(0).uniform(-0.15, 0.15, y.size)
        ax.scatter(xj, y, s=3, color=["#F0961C", "#2A8DB5"][k], alpha=0.5, lw=0)
        ax.plot([k - 0.25, k + 0.25], [np.median(y)] * 2, color="#2B2B2B", lw=1.4)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks([0, 1], ["sensor 0", "sensors 0, 2"]); ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel(r"$\partial T/\partial k_{21}$ on the fiber"); ax.set_title("3-chain: a sensor fixes sign")
    for ax, L in zip(axs, "abcd"):
        ax.text(-0.38, 1.12, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "Figure_06_sign_nonidentifiability"); return fig


# ----------------------------------------------------------------------------- connectome helpers
LAYER_COL = {"L1": "#2A8DB5", "L2": "#7B5EA7", "L3": "#A8784C", "L4": "#4F9A5E", "L5": "#9C2A6B"}
LAYER_NAME = {"L1": "L1 hydrological", "L2": "L2 atmospheric", "L3": "L3 sorption/sediment",
              "L4": "L4 uptake", "L5": "L5 transformation"}


def _connectome():
    import exp_ghi_connectome as cg
    K, d, W, m0, ix, layer = cg.build()
    return cg, K, d, W, m0, ix, layer


def fig3_connectome():
    cg, K, d, W, m0, ix, layer = _connectome()
    nodes = cg.NODES
    fig = plt.figure(figsize=(7.2, 3.6))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    edges = []
    for (i, j), L in layer.items():
        w = 0.5 + 0.55 * (np.log10(K[i, j]) + 4)
        edges.append((nodes[i], nodes[j], w, LAYER_COL[L], 0.85))
    pl.chord(ax, nodes, cg.GROUP, edges, label_size=7)
    for k, (L, c) in enumerate(LAYER_COL.items()):
        ax.plot([-1.55, -1.38], [-1.30 - 0.11 * k] * 2, color=c, lw=2)
        ax.text(-1.33, -1.30 - 0.11 * k, LAYER_NAME[L], fontsize=6.5, va="center")
    ax.set_ylim(-1.85, 1.5)
    ax.text(-1.6, 1.42, "a", fontsize=10, weight="bold")
    # b: connectivity matrix (log10 rate)
    axb = fig.add_axes([0.53, 0.40, 0.30, 0.56])
    M = np.where(K > 0, np.log10(np.where(K > 0, K, 1)), np.nan)
    im = axb.imshow(M, cmap=ST.SEQ, vmin=-4, vmax=0)
    axb.set_xticks(range(len(nodes)), nodes, rotation=90, fontsize=6); axb.set_yticks(range(len(nodes)), nodes, fontsize=6)
    axb.set_xlabel("to (receiving compartment)", fontsize=7); axb.set_ylabel("from", fontsize=7)
    cb = fig.colorbar(im, ax=axb, fraction=0.046, pad=0.02); cb.set_label(r"log$_{10}$ k (d$^{-1}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    axb.text(-0.35, 1.03, "b", transform=axb.transAxes, fontsize=10, weight="bold")
    # c: information layers (not mass transfer): sensors C (L7) and risk weights W (L8)
    axc = fig.add_axes([0.53, 0.02, 0.30, 0.13])
    C = np.array([[1.0 if v in cg.SENSORS else 0.0 for v in nodes]])
    Z = np.vstack([C, (W.T > 0).astype(float) * np.r_[1, 1, 1, 1, 1][:, None] * np.minimum(W.T, 5) / 5])
    axc.imshow(Z, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    axc.set_yticks(range(6), ["L7 sensors", "L8 total", "L8 water", "L8 biota", "L8 toxicity", "L8 groundw."], fontsize=5.5)
    axc.set_xticks(range(len(nodes)), [""] * len(nodes))
    axc.text(-0.35, 1.05, "c", transform=axc.transAxes, fontsize=10, weight="bold")
    axc.set_xlabel("sensor (L7) and risk-weight (L8) operators: act on m, not part of A", fontsize=6.5)
    save(fig, "Figure_07_multilayer_connectome"); return fig


def fig5_decomposition():
    mdf = pd.read_csv(os.path.join(TAB, "exp_g_motif_decomposition.csv"))
    sc = pd.read_csv(os.path.join(TAB, "exp_j_scalability.csv"))
    mids = [f"M{r:02d}" for r in range(1, 33)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axs[0]
    shares = mdf[mids].div(mdf.J, axis=0)
    top = shares.mean().sort_values(ascending=False).index[:6].tolist()
    cols = ["#145673", "#2A8DB5", "#A9D3E6", "#9C2A6B", "#4F9A5E", "#F0961C"]
    left = np.zeros(len(mdf))
    parts = [("length-0 walks", mdf.J0 / mdf.J, "#BBBBBB", "")]
    parts += [(f"{m} {mt.MOTIFS[m][0]}", shares[m], c, "") for m, c in zip(top, cols)]
    parts += [("other dictionary motifs", shares.drop(columns=top).sum(1), "#DDDDDD", "///"),
              ("non-dictionary 4-node", mdf.other_lib / mdf.J, "#F6DDB8", ".."),
              ("five or more compartments", mdf.other_big / mdf.J, "#A8784C", "")]
    y = np.arange(len(mdf))
    for lab, v, c, h in parts:
        ax.barh(y, v, left=left, color=c, edgecolor="white", lw=0.3, hatch=h, label=lab)
        left += v.values
    ax.set_yticks(y, [m.replace(" exposure", "").replace("-weighted burden", "") for m in mdf.metric])
    ax.set_xlim(0, 1.0); ax.set_xlabel("share of cumulative risk")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2)
    ax.set_title(f"Connectome, residual ≤ {np.abs(mdf.residual / mdf.J).max():.0e}")
    ax = axs[1]
    g = sc[sc.config.str.startswith("distributed")].groupby("n")[["share_J0", "share_dictionary", "share_library", "share_big"]].mean()
    for col, lab, c, mk in (("share_dictionary", "KinetiMotif-32", "#2A8DB5", "o"), ("share_library", "other <=4-node", "#F0961C", "s"),
                            ("share_big", "> 4 compartments", "#A8784C", "^")):
        ax.plot(g.index, g[col], marker=mk, ms=3.5, color=c, lw=1, label=lab)
    ax.set_xlabel("compartments n"); ax.set_ylabel("share of risk"); ax.legend(frameon=False, fontsize=6)
    ax.set_title("Random graphs")
    ax = axs[2]
    for cfg, mk, col in (("point", "o", "#2A8DB5"), ("distributed", "s", "#F0961C")):
        g2 = sc[sc.config.str.startswith(cfg)].groupby("n")[["t_decomposition_s", "states"]].median()
        ax.loglog(g2.index, g2.t_decomposition_s, marker=mk, ms=3.5, color=col, lw=1, label=f"{cfg} source")
    ax.set_xlabel("compartments n"); ax.set_ylabel("runtime (s)"); ax.legend(frameon=False, fontsize=6, loc="upper left")
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([5, 10, 20, 40, 60], ["5", "10", "20", "40", "60"])
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 8)
    ax.set_title("Cost")
    for ax, L in zip(axs, "abc"):
        ax.text(-0.3, 1.1, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout(w_pad=1.5)
    save(fig, "Figure_09_motif_decomposition"); return fig


def fig7_amplification():
    from envirokinetish import kinetics as kn
    cg, K, d, W, m0, ix, layer = _connectome()
    lib = pd.read_csv(os.path.join(TAB, "complete_library_214.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.5, 1]})
    ax = axs[0]
    p = np.linspace(0, 0.99, 200); q = np.linspace(0, 0.99, 200)
    Pm, Qm = np.meshgrid(p, q)
    F = 1 / (1 - Pm * Qm)
    cs = ax.contourf(Pm, Qm, np.log10(F), levels=12, cmap=ST.SEQ)
    ax.contour(Pm, Qm, F, levels=[2, 5, 10, 50], colors="white", linewidths=0.6)
    ax.set_xlabel("p (forward exit share)"); ax.set_ylabel("q (return exit share)")
    cb = fig.colorbar(cs, ax=ax, fraction=0.046); cb.set_label(r"log$_{10}F$, $F=1/(1-pq)$", fontsize=6.5)
    ax.set_title("Reciprocal motif amplification")
    ax = axs[1]
    A = kn.state_matrix(K, d)
    B, h = kn.decompose(A); Q = B / h[None, :]
    N = np.linalg.inv(np.eye(len(h)) - Q)
    r = 1 - 1 / np.diag(N)
    order = np.argsort(-r)
    cols = [pl.GROUP_COLORS[cg.GROUP[cg.NODES[k]]] for k in order]
    ax.bar(range(len(r)), r[order], color=cols)
    ax.set_xticks(range(len(r)), [cg.NODES[k] for k in order], rotation=90, fontsize=6)
    ax.set_ylabel("first-return probability $r_i$"); ax.set_title("Connectome return")
    ax = axs[2]
    for scc, mk, c, lab in ((True, "o", "#2A8DB5", "strongly connected"), (False, "s", "#F0961C", "not strongly connected")):
        s = lib[lib.strongly_connected == scc]
        ax.scatter(s.max_return_prob, s.amplification, s=8, marker=mk, color=c, alpha=0.7, lw=0, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("max return probability"); ax.set_ylabel("max visit amplification $N_{ii}$")
    ax.legend(frameon=False, fontsize=6); ax.set_title("214-class library")
    for ax, L in zip(axs, "abc"):
        ax.text(-0.3, 1.06, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout()
    save(fig, "Figure_03_amplification"); return fig


def fig8_interaction():
    I = np.load(os.path.join(TAB, "exp_g_interaction_matrix.npy"))
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    v = np.nanmax(np.abs(I))
    from matplotlib.colors import SymLogNorm
    cmap = ST.DIV.copy(); cmap.set_bad("#EEEEEE")
    im = ax.imshow(I, cmap=cmap, norm=SymLogNorm(linthresh=1e-3, vmin=-v, vmax=v))
    ids = [f"M{r:02d}" for r in range(1, 33)]
    ax.set_xticks(range(32), ids, rotation=90, fontsize=6.5); ax.set_yticks(range(32), ids, fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("mixed second-order sensitivity of surface-water exposure\n(relative, per log-scaling of both motifs)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("Motif interaction matrix (grey: motif absent)", fontsize=8)
    save(fig, "Figure_10_motif_interaction"); return fig


def fig12_eix():
    cg, K, d, W, m0, ix, layer = _connectome()
    edf = pd.read_csv(os.path.join(TAB, "exp_g_connectome_edges.csv"))
    sdf = pd.read_csv(os.path.join(TAB, "exp_i_eix_vs_shapley.csv"))
    fig = plt.figure(figsize=(7.2, 5.6))
    for k, (met, L) in enumerate((("Surface-water exposure", "a"), ("Toxicity-weighted burden", "b"))):
        ax = fig.add_axes([0.0 + 0.5 * k, 0.40, 0.5, 0.58])
        col = f"elasticity_{met}"
        vmax = edf[col].abs().max()
        edges = [(r["from"], r["to"], 0.4 + 3.2 * np.sqrt(abs(r[col]) / vmax), pl.SAFE if r[col] < 0 else pl.HARM, 0.85)
                 for _, r in edf.iterrows() if abs(r[col]) > 1e-4 * vmax]
        pl.chord(ax, cg.NODES, cg.GROUP, edges, title=met, label_size=6.5)
        ax.text(-1.6, 1.42, L, fontsize=10, weight="bold")
    fig.text(0.5, 0.405, "edge colour: strengthening the transfer lowers (blue) or raises (red) the risk;  width: |elasticity|",
             ha="center", fontsize=7)
    ax = fig.add_axes([0.08, 0.06, 0.4, 0.27])
    s = sdf[sdf.metric == "Surface-water exposure"]
    y = np.arange(len(s))
    ax.barh(y + 0.2, s.symmetric, 0.38, color="#2A8DB5", label="EIX (exact, symmetric)")
    ax.barh(y - 0.2, s.shapley, 0.38, color="#BBBBBB", edgecolor="#2B2B2B", lw=0.4, hatch="///", label="exact Shapley")
    ax.set_yticks(y, s.edge, fontsize=6.5); ax.axvline(0, color="#2B2B2B", lw=0.6)
    ax.set_xlabel("contribution to change in surface-water exposure (d)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.text(-0.42, 1.04, "c", transform=ax.transAxes, fontsize=10, weight="bold")
    ax = fig.add_axes([0.58, 0.06, 0.4, 0.27])
    idf = pd.read_csv(os.path.join(TAB, "exp_i_interventions.csv"))
    mets = ["Total persistence", "Surface-water exposure", "Biota exposure", "Toxicity-weighted burden", "Groundwater exposure"]
    Z = 100 * idf[[f"rel_{m}" for m in mets]].values
    vm = np.max(np.abs(Z))
    from matplotlib.colors import SymLogNorm
    im = ax.imshow(Z, cmap=ST.DIV, norm=SymLogNorm(linthresh=1, vmin=-vm, vmax=vm), aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i, j]:.0f}" if abs(Z[i, j]) >= 1 else f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(Z[i, j]) > vm / 3 else "#2B2B2B")
    ax.set_xticks(range(5), ["total", "water", "biota", "toxicity", "groundw."], fontsize=6.5)
    ax.set_yticks(range(len(idf)), [s.split(" (")[0] for s in idf.intervention], fontsize=6.5)
    ax.set_title("change in risk (%) per intervention", fontsize=7)
    ax.text(-0.55, 1.04, "d", transform=ax.transAxes, fontsize=10, weight="bold")
    save(fig, "Figure_08_EIX"); return fig


# ----------------------------------------------------------------------------- real data figures
CACHE = os.environ.get("EKX_CACHE", os.path.join(HERE, "results", "cache"))
MODEL_STYLE = {
    "ADE (inverse Gaussian)": ("#F0961C", "--"), "Fractional chain (Caputo)": ("#7B5EA7", "-."),
    "MRMT 1-rate (graph M23 chain)": ("#4F9A5E", ":"), "MRMT 2-rate (graph)": ("#2A8DB5", "-"),
    "Lognormal": ("#A8784C", (0, (3, 1, 1, 1))), "Michaelis-Menten elimination": ("#9C2A6B", (0, (1, 1))),
    "Sequential trap (graph M29)": ("#1B9E8F", "-"),
}


def fig6_memory():
    import pickle
    D = pickle.load(open(os.path.join(CACHE, "tracer_fits.pkl"), "rb"))
    t, c = D["t"], D["c"]
    df = pd.read_csv(os.path.join(TAB, "exp_f_tracer_models.csv"))
    full = df[df.window == "full"].set_index("model")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axs[0]
    names = ["ADE (inverse Gaussian)", "Fractional chain (Caputo)", "Sequential trap (graph M29)", "MRMT 2-rate (graph)"]
    b = {nm: full.loc[nm] for nm in names}
    ax.plot(t, c, color="#BBBBBB", lw=0.8, label="observed")
    for nm in names:
        col, ls = MODEL_STYLE[nm]
        ax.plot(t, D["pred"][f"{nm}|full"], color=col, ls=ls, lw=1.1, label=nm.split(" (")[0])
    ax.set_xlabel("days since injection"); ax.set_ylabel("fluorescence signal")
    ax.legend(frameon=False, fontsize=6); ax.set_title("Breakthrough and tail")
    ax = axs[1]
    tt = np.linspace(0, 120, 400)
    for nm, nr in (("MRMT 1-rate (graph M23 chain)", 1), ("MRMT 2-rate (graph)", 2)):
        th = np.array(json.loads(full.loc[nm, "theta"]))
        betas, alphas = th[2::2][:nr], th[3::2][:nr]
        H = sum(bb * aa * aa * np.exp(-aa * tt) for bb, aa in zip(betas, alphas))
        col, ls = MODEL_STYLE[nm]
        ax.semilogy(tt, H, color=col, ls=ls, lw=1.2, label=nm.split(" (")[0])
    ax.set_xlabel("lag (d)"); ax.set_ylabel(r"memory kernel $H(t)$ (d$^{-2}$)")
    ax.legend(frameon=False, fontsize=6); ax.set_title("Hidden-reservoir memory")
    ax = axs[2]
    xs = pd.read_csv(os.path.join(TAB, "exp_f_tracer_xai_summary.csv"), index_col=0)
    labels = [c.split(" (")[0] for c in xs.columns]
    hid = xs.loc["hidden_time_share"].astype(float).values
    T = xs.loc["mean_residence_time_d"].astype(float).values
    ax.bar(range(len(hid)), T * (1 - hid), color="#2A8DB5", label="mobile (conduit)")
    ax.bar(range(len(hid)), T * hid, bottom=T * (1 - hid), color="#A8784C", hatch="///", edgecolor="white", label="hidden reservoirs")
    for k in range(len(hid)):
        ax.text(k, T[k] * 1.02, f"{100 * hid[k]:.0f}% hidden", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(hid)), labels); ax.set_ylabel("mean residence after lag (d)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0)); ax.set_title("Time attribution")
    ax.set_ylim(0, T.max() * 1.45)
    for ax, L in zip(axs, "abc"):
        ax.text(-0.3, 1.08, L, transform=ax.transAxes, fontsize=10, weight="bold")
    fig.tight_layout()
    save(fig, "Figure_12_memory_hidden_reservoirs"); return fig


def fig11_validation():
    import pickle
    D = pickle.load(open(os.path.join(CACHE, "tracer_fits.pkl"), "rb"))
    S = pickle.load(open(os.path.join(CACHE, "darus_store.pkl"), "rb"))
    df = pd.read_csv(os.path.join(TAB, "exp_f_tracer_models.csv"))
    dd = pd.read_csv(os.path.join(TAB, "exp_f_darus_models.csv"))
    t, c = D["t"], D["c"]
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.42)
    # a: hold-out forecast with prediction bands
    ax = fig.add_subplot(gs[0, 0:2])
    ax.plot(t, c, color="#BBBBBB", lw=0.8, label="observed")
    for nm, (lo, hi, p) in D["bands"].items():
        col, ls = MODEL_STYLE.get(nm, ("#2B2B2B", "-"))
        ax.fill_between(t, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(t, p, color=col, ls=ls, lw=1.1, label=nm.split(" (")[0])
    ax.axvline(110, color="#2B2B2B", lw=0.7)
    ax.text(112, 0.55, "forecast", fontsize=6.5)
    ax.set_xlabel("days since injection"); ax.set_ylabel("fluorescence signal")
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="lower left"); ax.set_title("EPA tracer: calibrated to day 110, 95% bands")
    # b: tracer metric comparison
    ax = fig.add_subplot(gs[0, 2])
    full = df[df.window == "full"].set_index("model"); h1 = df[df.window == "cal110"].set_index("model")
    order = full.sort_values("RMSE").index
    y = np.arange(len(order))
    ax.barh(y + 0.2, full.loc[order, "RMSE"], 0.38, color="#2A8DB5", label="full-window fit")
    ax.barh(y - 0.2, h1.loc[order, "holdout_RMSE"], 0.38, color="#F0961C", hatch="///", edgecolor="white", label="hold-out (>110 d)")
    short = {"Michaelis-Menten elimination": "MM elimination", "Haldane elimination": "Haldane", "Tanks-in-series (gamma)": "Tanks (gamma)"}
    ax.set_yticks(y, [short.get(o, o.split(" (")[0]) for o in order], fontsize=6)
    ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("RMSE (log scale)"); ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.set_title("14 kinetic families")
    # c-e: DaRUS extrapolation at the sensor for three isotherms
    for k, iso in enumerate(("linear", "freundlich", "langmuir")):
        ax = fig.add_subplot(gs[1, k])
        te, ye, tcut, Y = S[(iso, "obs")]
        sub = dd[dd.isotherm == iso]
        bc = sub[sub["class"] == "classical"].sort_values("extrap_RMSE").iloc[0].model
        ax.plot(te, ye, color="#BBBBBB", lw=2.2, label="simulation (DaRUS)")
        gbest = sub[sub["class"] != "classical"].sort_values("extrap_RMSE").iloc[0].model
        ax.plot(te, S[(iso, gbest)], color="#2A8DB5", lw=1.1, label=gbest.split(" (")[0])
        ax.plot(te, S[(iso, bc)], color="#F0961C", ls="--", lw=1.1, label=bc.split(" (")[0])
        ax.axvline(tcut, color="#2B2B2B", lw=0.7)
        ax.set_xlabel("time"); ax.set_ylabel("dissolved c at x = 0.48" if k == 0 else "")
        ax.set_title(f"{iso.capitalize()} isotherm"); ax.legend(frameon=False, fontsize=5.8, loc="lower right")
    for L, (xx, yy) in zip("abcde", ((0.06, 0.95), (0.69, 0.95), (0.06, 0.47), (0.36, 0.47), (0.66, 0.47))):
        fig.text(xx - 0.05, yy, L, fontsize=10, weight="bold")
    save(fig, "Figure_11_real_validation"); return fig


def figS1_flux_chords():
    """Supplementary: time-integrated transfer flux k_ij z_i before and after aeration (I3)."""
    from envirokinetish import kinetics as kn
    cg, K, d, W, m0, ix, layer = _connectome()
    ch, rm, cost = cg.to_changes(cg.INTERVENTIONS["I3 Aeration (SW->AIR x5)"], K, d, ix)
    K2, d2 = cg.apply(K, d, ch, rm)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    fl = []
    for KK, dd_ in ((K, d), (K2, d2)):
        z = kn.resolvent(kn.state_matrix(KK, dd_)) @ m0
        fl.append({(i, j): KK[i, j] * z[i] for i, j in zip(*np.nonzero(KK))})
    vmax = max(max(f.values()) for f in fl)
    for ax, f, title in zip(axs, fl, ("Baseline", "Aeration (SW->AIR x5)")):
        edges = []
        for (i, j), v in f.items():
            if v > 1e-3 * vmax:
                edges.append((cg.NODES[i], cg.NODES[j], 0.3 + 3.5 * np.sqrt(v / vmax), LAYER_COL[layer[(i, j)]], 0.85))
        pl.chord(ax, cg.NODES, cg.GROUP, edges, title=title, label_size=6.5)
    fig.text(0.5, 0.02, "width: time-integrated transfer flux (mass units) after a unit release to surface water; colour: layer", ha="center", fontsize=7)
    save(fig, "Figure_S1_flux_chords"); return fig


def main():
    fig2_motifs(); fig7_amplification(); fig4_paradox_atlas(); fig9_critical()
    fig10_identifiability(); fig3_connectome(); fig12_eix(); fig5_decomposition(); fig8_interaction()
    fig11_validation(); fig6_memory(); figS1_flux_chords()
    plt.close("all")


if __name__ == "__main__":
    main()
