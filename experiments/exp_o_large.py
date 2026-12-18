"""Experiment O: 1,000-10,000-compartment networks (sparse).

For each network: LU factorisation; cumulative burdens and three risk
potentials; risk gradients of every edge (O(nnz)); verification of 30 random
edges by Sherman-Morrison against a refactorised model and by central finite
differences; harmful-edge acyclicity check; KinetiMotif-119 + HyperMotif
decomposition for a localized source; timing."""
import time

import networkx as nx
import numpy as np
import pandas as pd

from envirokinetish import largegraph as lg


def one(kind, n_target, seed):
    rng = np.random.default_rng(seed + n_target)
    if kind == "watershed":
        M, _ = lg.watershed(n_target // 5, rng)
        n = M.n; src = 5 * (n // 5 - 1)
        W = np.zeros((n, 3)); W[:, 0] = 1.0; W[3, 1] = 1.0; W[0, 2] = 1.0
    else:
        M = lg.random_geometric(n_target, rng); n = M.n
        from scipy.sparse.csgraph import connected_components
        import scipy.sparse as sp
        G = sp.csr_matrix((np.ones(len(M.src)), (M.src, M.dst)), shape=(n, n))
        nc, lab = connected_components(G, directed=True, connection="strong")
        src = int(np.nonzero(lab == np.argmax(np.bincount(lab)))[0][0])
        W = np.zeros((n, 3)); W[:, 0] = 1.0
    m0 = np.zeros(n); m0[src] = 1.0
    t0 = time.perf_counter(); tf = M.factor(); z = M.z(m0)
    if kind != "watershed":
        reach = np.nonzero(z > 1e-12 * z.max())[0]
        rec = int(reach[np.argsort(z[reach])[len(reach) // 4]]); W[rec, 1] = 1.0
        W[np.argsort(-z)[:20], 2] = 1.0
    P = M.P(W); t_solve = time.perf_counter() - t0
    t0 = time.perf_counter(); G = M.edge_gradients(z, P); t_grad = time.perf_counter() - t0
    J = W.T @ z
    # verification on 30 random edges with nonzero gradient
    nzE = np.nonzero(np.abs(G[:, 1]) > 1e-14 * np.abs(G[:, 1]).max())[0]
    pick = rng.choice(nzE if len(nzE) >= 30 else np.arange(len(M.k)), min(30, len(M.k)), replace=False)
    sm_err = 0.0; fd_err = 0.0
    for e in pick:
        dJ, den = M.finite_edge_change(e, 0.5 * M.k[e], z, P)
        M2 = M.rebuilt(e, 0.5 * M.k[e]); M2.factor()
        J2 = W.T @ M2.z(m0)
        sm_err = max(sm_err, float(np.max(np.abs(J + dJ - J2) / J)))
        h = 1e-3 * M.k[e]
        Mp = M.rebuilt(e, h); Mp.factor(); Mm = M.rebuilt(e, -h); Mm.factor()
        fd = (W.T @ Mp.z(m0) - W.T @ Mm.z(m0)) / (2 * h)
        fd_err = max(fd_err, float(np.max(np.abs(fd - G[e]) / np.maximum(np.abs(G[e]), 1e-9 * J / M.k[e]))))
    # harmful-edge acyclicity for each metric (Proposition S5)
    acyclic = []
    for l in range(3):
        g = P[M.dst, l] - P[M.src, l]
        tol = 1e-12 * max(P[:, l].max(), 1e-300)
        H = nx.DiGraph(); H.add_edges_from(zip(M.src[g > tol].tolist(), M.dst[g > tol].tolist()))
        acyclic.append(nx.is_directed_acyclic_graph(H))
    # motif decomposition for the receptor metric
    t0 = time.perf_counter(); dec = M.km119(m0, W[:, 1]); t_dec = time.perf_counter() - t0
    t0 = time.perf_counter(); H = M.hypermotif(m0, W[:, 1], dec); t_h = time.perf_counter() - t0
    Jr = dec["J"]
    top_h = sorted(H["signatures"].items(), key=lambda kv: -abs(kv[1]))[:3]
    return dict(kind=kind, n=n, edges=len(M.k), nnz=M.A.nnz, t_factor_s=tf, t_solves_s=t_solve, t_all_gradients_s=t_grad,
                sm_max_rel_err=sm_err, fd_max_rel_err=fd_err, harmful_acyclic=all(acyclic),
                J_total=J[0], J_receptor=J[1], km119_states=dec["n_states"], t_km119_s=t_dec, t_hyper_s=t_h,
                share_monad=dec["monad"] / Jr if Jr else np.nan, share_km119=sum(dec["classes"].values()) / Jr if Jr else np.nan,
                share_long=dec["big"] / Jr if Jr else np.nan, km119_residual=abs(dec["residual"]) / Jr if Jr else np.nan,
                n_scc=H["n_scc"], hyper_classes=len(H["signatures"]), hyper_residual=abs(H["residual"]) / Jr if Jr else np.nan,
                chain_residual=abs(H["chain_total_residual"]) / Jr if Jr else np.nan,
                top_hyper="; ".join(f"{k}:{v / Jr:.3f}" for k, v in top_h))


def run(sizes=(1000, 2000, 5000, 10000), seed=9):
    rows = []
    for kind in ("watershed", "geometric"):
        for n in sizes:
            rows.append(one(kind, n, seed))
    return pd.DataFrame(rows)
