"""KinetiMotif-119 and HyperMotif decompositions, and adaptive motif discovery.

KinetiMotif-119.  Every walk support is walk-realizable (Theorem S22), so the
exact walk-support decomposition of decomposition.py resolves risk into the 119
realizable support classes on 2-4 compartments (2 dyads, 8 triads, 109
tetrads) plus the 'monad' (walks that never leave their source) plus the
remainder carried by walks that visit five or more compartments.  The 20
realizable classes of the original 32-motif dictionary keep their M-labels as
aliases.

HyperMotif.  The remainder carried by long walks (>= 5 compartments) is
resolved exactly by the strongly-connected-component (SCC) chain each walk
traverses.  The SCCs visited by a walk, in visiting order, form a directed path
C1 -> ... -> Cm of the condensation; summing over all walks with a given chain
gives  J_chain = w_Cm^T R_Cm A_{Cm,Cm-1} ... A_{C2,C1} R_C1 m0_C1  with
R_C = (-A_CC)^{-1}.  Short walks are removed from each chain using the
per-support contributions of the lattice programme (a support's chain is the
ordered list of SCCs it meets), so the long-walk remainder is split exactly by
chain.  Chains are grouped into HyperMotif classes by a compressed signature
(number of SCCs crossed, number of cyclic SCCs, largest SCC size bin).
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np

from .decomposition import walk_quantities
from .motifs import CANON_TO_MOTIF, canonical, enumerate_classes, walk_realizable_condensation, decode

__all__ = ["KM119", "km119_index", "decompose_km119", "hypermotif", "adaptive_dictionary",
           "size_bin"]


def _build_km119():
    rows = []
    for k in (2, 3, 4):
        for code in enumerate_classes(k):
            _, e = decode(code)
            if walk_realizable_condensation(e, k):
                rows.append((k, len(e), code))
    rows.sort()
    table = {}
    for idx, (k, ne, code) in enumerate(rows, start=1):
        alias = CANON_TO_MOTIF.get(code)
        table[code] = {"id": f"K{idx:03d}", "nodes": k, "edges": ne,
                       "alias": alias[0] if alias else None}
    return table


KM119 = None


def km119_index():
    global KM119
    if KM119 is None:
        KM119 = _build_km119()
    return KM119


def size_bin(s):
    return "1" if s == 1 else ("2-3" if s <= 3 else ("4-10" if s <= 10 else ">10"))


def _scc(A, Q):
    n = A.shape[0]
    G = nx.DiGraph(); G.add_nodes_from(range(n))
    r, c = np.nonzero(Q)
    G.add_edges_from(zip(c.tolist(), r.tolist()))   # Q[x,u] > 0 : u -> x
    C = nx.condensation(G)
    comp = np.empty(n, int)
    for cid in C.nodes:
        for v in C.nodes[cid]["members"]:
            comp[v] = cid
    order = list(nx.topological_sort(C))
    return C, comp, order


def decompose_km119(A, m0, w):
    """Exact decomposition into monad + 119 support classes + long-walk remainder,
    with per-support contributions (for HyperMotif).  Pure re-labelling of
    decomposition.motif_decomposition with support bookkeeping."""
    Q, c, h = walk_quantities(A, w)
    n = A.shape[0]
    m0 = np.asarray(m0, float)
    N = np.linalg.inv(np.eye(n) - Q)
    g = c @ N
    J = float(g @ m0)
    out_nb = [np.nonzero(Q[:, u])[0].tolist() for u in range(n)]
    table = km119_index()
    level = defaultdict(lambda: defaultdict(float))
    for v in range(n):
        if m0[v] != 0:
            level[(frozenset([v]), frozenset())][v] += m0[v]
    classes = defaultdict(float); by_support = defaultdict(float); monad = 0.0
    big_from = defaultdict(float)      # (support S, node x) -> weight entering a 5th node x
    cache = {}
    nstates = 0
    while level:
        nxt = defaultdict(lambda: defaultdict(float))
        for (S, E), alpha in level.items():
            nstates += 1
            nodes = sorted(S); idx = {v: k for k, v in enumerate(nodes)}; s = len(nodes)
            QE = np.zeros((s, s))
            for (a, b) in E:
                QE[idx[b], idx[a]] = Q[b, a]
            beta = np.linalg.solve(np.eye(s) - QE, np.array([alpha.get(v, 0.0) for v in nodes]))
            term = float(c[nodes] @ beta)
            by_support[S] += term
            if not E:
                monad += term
            else:
                key = (S, E)
                if key not in cache:
                    e = [(idx[a], idx[b]) for (a, b) in E]
                    cache[key] = canonical(e, s)
                classes[table[cache[key]]["id"]] += term
            for u in nodes:
                bu = beta[idx[u]]
                if bu == 0.0:
                    continue
                for x in out_nb[u]:
                    if (u, x) in E:
                        continue
                    wgt = bu * Q[x, u]
                    if x not in S and s >= 4:
                        big_from[(S, x)] += wgt
                    else:
                        nxt[(S | {x}, E | {(u, x)})][x] += wgt
        level = nxt
    big = sum(v * g[x] for (S, x), v in big_from.items())
    parts = monad + sum(classes.values()) + big
    return {"J": J, "monad": monad, "classes": dict(classes), "big": float(big),
            "residual": J - parts, "by_support": dict(by_support), "n_states": nstates,
            "Q": Q, "c": c, "N": N}


def hypermotif(A, m0, w, dec=None, max_chain=6):
    """Exact SCC-chain split of the long-walk remainder (>= 5 compartments).
    Returns dict signature -> contribution, plus per-chain values and residual."""
    if dec is None:
        dec = decompose_km119(A, m0, w)
    Q = dec["Q"]
    n = A.shape[0]
    m0 = np.asarray(m0, float); w = np.asarray(w, float)
    C, comp, order = _scc(A, Q)
    members = {cid: sorted(C.nodes[cid]["members"]) for cid in C.nodes}
    pos = {cid: k for k, cid in enumerate(order)}
    Rinv = {}
    for cid, mem in members.items():
        Rinv[cid] = np.linalg.inv(-A[np.ix_(mem, mem)])
    # chain contributions: propagate state vectors along condensation paths
    chain_J = defaultdict(float)
    frontier = []
    for cid in order:
        mem = members[cid]
        if np.any(m0[mem] != 0):
            x = Rinv[cid] @ m0[mem]
            frontier.append(((cid,), x))
    while frontier:
        new = []
        for path, x in frontier:
            last = path[-1]; mem = members[last]
            chain_J[path] += float(w[mem] @ x)
            for nb in C.successors(last):
                memb = members[nb]
                y = Rinv[nb] @ (A[np.ix_(memb, mem)] @ x)
                if np.any(y != 0):
                    new.append((path + (nb,), y))
        frontier = new
    # short-walk contributions per chain
    short = defaultdict(float)
    for S, val in dec["by_support"].items():
        cs = tuple(sorted({comp[v] for v in S}, key=lambda c_: pos[c_]))
        short[cs] += val
    long_by_chain = {p: chain_J[p] - short.get(p, 0.0) for p in chain_J}
    sig = defaultdict(float)
    for p, v in long_by_chain.items():
        sizes = [len(members[c_]) for c_ in p]
        ncyc = sum(1 for s in sizes if s > 1)
        key = f"H[{min(len(p), max_chain)}{'+' if len(p) > max_chain else ''} SCC|{min(ncyc, 3)}{'+' if ncyc > 3 else ''} cyclic|max {size_bin(max(sizes))}]"
        sig[key] += v
    resid = dec["big"] - sum(long_by_chain.values())
    return {"signatures": dict(sig), "chains": long_by_chain, "residual": resid,
            "chain_total_residual": dec["J"] - sum(chain_J.values()), "n_scc": len(members)}


def adaptive_dictionary(contrib_list, eps=0.05):
    """Adaptive motif discovery.  contrib_list: list of dicts class -> signed
    contribution (e.g. motif-resolved risk changes of many interventions or many
    graphs).  Greedily selects the smallest set of classes whose contributions
    explain >= 1 - eps of the total absolute mass in every item on average."""
    keys = sorted({k for d in contrib_list for k in d})
    X = np.array([[abs(d.get(k, 0.0)) for k in keys] for d in contrib_list])
    tot = X.sum(1, keepdims=True); zero = tot[:, 0] == 0; tot[tot == 0] = 1
    X = X / tot
    chosen, cover = [], zero.astype(float)
    while cover.mean() < 1 - eps and len(chosen) < len(keys):
        gains = X.sum(0)
        gains[[keys.index(c) for c in chosen]] = -1
        k = int(np.argmax(gains))
        chosen.append(keys[k]); cover += X[:, k]
    return chosen, float(cover.mean())
