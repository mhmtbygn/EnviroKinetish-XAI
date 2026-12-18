"""KinetiMotif-32 feature extractor: 32 motifs x 16 features (512) + 496 pairwise
motif-interaction features = 1008.  Absent or unidentifiable quantities are NaN
and are reported in an explicit mask; nothing is silently set to zero."""
from __future__ import annotations

import itertools

import numpy as np

from .decomposition import motif_decomposition
from .kinetics import edge_operator, resolvent, simulate, state_matrix
from .memory import integrated_kernel
from .motifs import MOTIF_IDS, induced_instances

FEATURE_NAMES = [
    "count", "intensity", "coherence", "flux_share",
    "risk_share", "max_burden", "t_max_burden", "residence_time",
    "first_return_prob", "return_amplification", "integrated_memory", "hidden_burden",
    "risk_gradient", "interaction_sensitivity", "robust_width", "identifiability",
]
PAIRS = list(itertools.combinations(range(32), 2))


def _reach(adj, src):
    seen = set(src); st = list(src)
    while st:
        u = st.pop()
        for v in np.nonzero(adj[u])[0]:
            if v not in seen:
                seen.add(int(v)); st.append(int(v))
    return seen


def extract(K, d, m0, w, t, sensors=None, inputs=None, hidden=None, g_width=None,
            interactions=True, decomposition=None):
    n = K.shape[0]
    A = state_matrix(K, d)
    R = resolvent(A)
    m0 = np.asarray(m0, float); w = np.asarray(w, float)
    z = R @ m0
    P = R.T @ w
    J = float(w @ z)
    if not J > 0:
        J = float('nan')   # undefined ratios are reported as NaN, never as zero
    h = -np.diag(A)
    Q = (A + np.diag(h)) / h[None, :]
    M = simulate(A, m0, t)
    dec = decomposition or motif_decomposition(A, m0, w)
    inst = induced_instances(K)
    by = {m: [] for m in MOTIF_IDS}
    for mid, nodes, edges in inst:
        by[mid].append((nodes, edges))
    kmax = K.max() if K.max() > 0 else 1.0
    flux_tot = sum(K[i, j] * z[i] for i, j in zip(*np.nonzero(K)))
    adj = K > 0
    obs_ok = None
    if sensors is not None and inputs is not None:
        out_reach = _reach(adj.T, sensors)   # nodes that can reach a sensor
        in_reach = _reach(adj, inputs)
        obs_ok = np.array([(v in out_reach) and (v in in_reach) for v in range(n)], float)
    F = np.full((32, 16), np.nan)
    Bmot = []
    for r, mid in enumerate(MOTIF_IDS):
        L = by[mid]
        F[r, 0] = len(L)
        F[r, 4] = dec["motif"].get(mid, 0.0) / J   # defined even when count = 0 (walk-support)
        if not L:
            Bmot.append(None)
            continue
        ws = [np.array([K[i, j] for i, j in e]) / kmax for _, e in L]
        gm = [np.exp(np.mean(np.log(x))) for x in ws]
        F[r, 1] = float(np.sum(gm))
        F[r, 2] = float(np.mean([g / x.mean() for g, x in zip(gm, ws)]))
        E = sorted({e for _, es in L for e in es})
        U = sorted({v for nodes, _ in L for v in nodes})
        F[r, 3] = sum(K[i, j] * z[i] for i, j in E) / flux_tot if flux_tot > 0 else np.nan
        burden = M[:, U].sum(1) / max(m0.sum(), 1e-300)
        F[r, 5] = burden.max(); F[r, 6] = t[np.argmax(burden)]
        F[r, 7] = z[U].sum() / max(m0.sum(), 1e-300)
        rets, amps, mems = [], [], []
        for nodes, _ in L:
            idx = list(nodes)
            Ns = np.linalg.inv(np.eye(len(idx)) - Q[np.ix_(idx, idx)])
            rets.append(np.mean(1 - 1 / np.diag(Ns))); amps.append(np.mean(np.diag(Ns)))
            if len(idx) < n:
                Kint = integrated_kernel(A, idx)
                mems.append(Kint.sum() / h[idx].sum())
        F[r, 8] = np.mean(rets); F[r, 9] = np.mean(amps)
        F[r, 10] = np.mean(mems) if mems else np.nan
        if hidden is not None:
            hid = [v for v in U if hidden[v]]
            F[r, 11] = z[hid].sum() / z.sum() if hid else 0.0
        F[r, 12] = np.mean([(P[j] - P[i]) * z[i] for i, j in E]) / J
        Bm = sum(K[i, j] * edge_operator(n, i, j) for i, j in E)   # log-scale operator
        Bmot.append((Bm, set(E)))
        F[r, 13] = float(2 * w @ R @ Bm @ R @ Bm @ R @ m0 + w @ R @ Bm @ R @ m0) / J
        if g_width is not None:
            F[r, 14] = float(np.mean([g_width[i, j] for i, j in E]))
        if obs_ok is not None:
            F[r, 15] = float(np.mean(obs_ok[U]))
    core = F.ravel()
    inter = np.full(len(PAIRS), np.nan)
    if interactions:
        for p, (a, b) in enumerate(PAIRS):
            if Bmot[a] is None or Bmot[b] is None:
                continue
            Ba, Ea = Bmot[a]; Bb, Eb = Bmot[b]
            shared = Ea & Eb
            C = sum((K[i, j] * edge_operator(n, i, j) for i, j in shared), np.zeros((n, n)))
            inter[p] = float(w @ R @ Ba @ R @ Bb @ R @ m0 + w @ R @ Bb @ R @ Ba @ R @ m0 + w @ R @ C @ R @ m0) / J
    full = np.r_[core, inter]
    return full, ~np.isnan(full), dec


def names():
    core = [f"{m}_{f}" for m in MOTIF_IDS for f in FEATURE_NAMES]
    inter = [f"I_{MOTIF_IDS[a]}_{MOTIF_IDS[b]}" for a, b in PAIRS]
    return core + inter
