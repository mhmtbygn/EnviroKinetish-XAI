"""Exact motif-resolved risk decomposition by walk-support lattice dynamic programming.

J = c^T N m0,  c = w / h,  N = (I - Q)^{-1},  Q = B H^{-1}.
Every walk pi = (v0..vk) carries omega(pi) = c_{vk} m0_{v0} prod Q_{v_{r+1} v_r}.
phi(pi) = isomorphism class of the support digraph of pi (distinct visited nodes
and distinct traversed edges).  Because supports only grow along a walk, the set
of (support, current node) states forms a lattice ordered by edge count.  Walks
that remain inside a fixed support are summed in closed form with
(I - Q_E)^{-1}; walks that leave the <=4-node region are summed exactly with the
global row vector c^T N.  The result is an exact partition of J:

    J = J0 + sum_r J_{M_r} + J_lib(non-dictionary <=4-node classes) + J_{>4 nodes}.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .kinetics import decompose
from .motifs import CANON_TO_MOTIF, canonical

__all__ = ["motif_decomposition", "enumerate_walks", "tail_bound", "walk_quantities"]


def walk_quantities(A, w):
    B, h = decompose(A)
    Q = B / h[None, :]
    c = np.asarray(w, float) / h
    return Q, c, h


def _class_label(S, E, cache):
    key = (S, E)
    if key in cache:
        return cache[key]
    nodes = sorted(S)
    idx = {v: k for k, v in enumerate(nodes)}
    e = [(idx[a], idx[b]) for (a, b) in E]
    code = canonical(e, len(nodes))
    mids = CANON_TO_MOTIF.get(code)
    lab = (mids[0] if mids else "lib"), code
    cache[key] = lab
    return lab


def motif_decomposition(A, m0, w, max_nodes=4, return_states=False):
    """Exact decomposition.  Returns dict with keys J, J0, motif (dict M01..M32),
    library (dict code->value for non-dictionary <=4-node classes), big (>4 nodes),
    residual (J - sum of parts, should be ~1e-15 relative)."""
    Q, c, h = walk_quantities(A, w)
    n = A.shape[0]
    m0 = np.asarray(m0, float)
    N = np.linalg.inv(np.eye(n) - Q)
    g = c @ N  # exact continuation value of a walk sitting at node x
    J = float(g @ m0)
    out_nb = [np.nonzero(Q[:, u])[0].tolist() for u in range(n)]

    level = defaultdict(lambda: defaultdict(float))  # (S,E) -> {node: alpha}
    for v in range(n):
        if m0[v] != 0:
            level[(frozenset([v]), frozenset())][v] += m0[v]

    res = {"J0": 0.0, "motif": defaultdict(float), "library": defaultdict(float), "big": 0.0}
    cache = {}
    nstates = 0
    while level:
        nxt = defaultdict(lambda: defaultdict(float))
        for (S, E), alpha in level.items():
            nstates += 1
            nodes = sorted(S)
            idx = {v: k for k, v in enumerate(nodes)}
            s = len(nodes)
            QE = np.zeros((s, s))
            for (a, b) in E:
                QE[idx[b], idx[a]] = Q[b, a]
            al = np.array([alpha.get(v, 0.0) for v in nodes])
            beta = np.linalg.solve(np.eye(s) - QE, al)
            term = float(c[nodes] @ beta)
            if not E:
                res["J0"] += term
            else:
                lab, code = _class_label(S, E, cache)
                if lab == "lib":
                    res["library"][code] += term
                else:
                    res["motif"][lab] += term
            for u in nodes:
                bu = beta[idx[u]]
                if bu == 0.0:
                    continue
                for x in out_nb[u]:
                    if (u, x) in E:
                        continue
                    wgt = bu * Q[x, u]
                    if x not in S and s >= max_nodes:
                        res["big"] += wgt * g[x]
                    else:
                        nxt[(S | {x}, E | {(u, x)})][x] += wgt
        level = nxt
    parts = res["J0"] + sum(res["motif"].values()) + sum(res["library"].values()) + res["big"]
    out = {
        "J": J, "J0": res["J0"], "motif": dict(res["motif"]), "library": dict(res["library"]),
        "big": res["big"], "residual": J - parts, "n_states": nstates,
    }
    out["other"] = sum(res["library"].values()) + res["big"]
    return out


def enumerate_walks(A, m0, w, max_len):
    """Brute-force walk enumeration up to length max_len (verification only)."""
    Q, c, h = walk_quantities(A, w)
    n = A.shape[0]
    m0 = np.asarray(m0, float)
    acc = defaultdict(float)
    cache = {}
    stack = [((v,), m0[v]) for v in range(n) if m0[v] != 0]
    while stack:
        path, wt = stack.pop()
        S = frozenset(path); E = frozenset(zip(path[:-1], path[1:]))
        if not E:
            acc["J0"] += wt * c[path[-1]]
        elif len(S) > 4:
            acc["big"] += wt * c[path[-1]]
        else:
            lab, code = _class_label(S, E, cache)
            acc[lab if lab != "lib" else ("lib", code)] += wt * c[path[-1]]
        if len(path) - 1 < max_len:
            u = path[-1]
            for x in np.nonzero(Q[:, u])[0]:
                stack.append((path + (int(x),), wt * Q[x, u]))
    return dict(acc)


def tail_bound(A, m0, w, K):
    """Certified bound on the walk-length tail sum_{k>K} c^T Q^k m0.

    Uses the weighted column-sum norm with weights y^T = 1^T N, for which
    y^T Q = y^T - 1^T, so ||Q||_y = gamma = 1 - 1/max(y) < 1 (proved in SI)."""
    Q, c, h = walk_quantities(A, w)
    n = A.shape[0]
    N = np.linalg.inv(np.eye(n) - Q)
    y = np.ones(n) @ N
    gamma = 1.0 - 1.0 / y.max()
    m0 = np.asarray(m0, float)
    bound = np.max(c / y) * (y @ m0) * gamma ** (K + 1) / (1 - gamma)
    exact = float(c @ np.linalg.matrix_power(Q, K + 1) @ N @ m0)
    return float(bound), exact, float(gamma)
