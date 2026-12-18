"""Sparse, large-graph versions of the core EnviroKinetish operations
(1,000-10,000+ compartments): resolvent solves by sparse LU, all-edge risk
gradients in O(nnz), exact finite edge changes (Sherman-Morrison, one extra
solve), exact walk-support decomposition for localized sources, KinetiMotif-119
labelling and HyperMotif SCC-chain split, and a watershed network generator."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from .hypermotif import km119_index, size_bin
from .motifs import canonical

__all__ = ["sparse_state_matrix", "SparseModel", "watershed", "random_geometric"]


def sparse_state_matrix(n, rows, cols, rates, d):
    """A[j,i] = k_ij for each edge i->j, A[i,i] = -(sum_j k_ij + d_i)."""
    rows = np.asarray(rows); cols = np.asarray(cols); rates = np.asarray(rates, float)
    out = np.bincount(rows, weights=rates, minlength=n)
    A = sp.csr_matrix((np.r_[rates, -(out + d)], (np.r_[cols, np.arange(n)], np.r_[rows, np.arange(n)])), shape=(n, n))
    return A


class SparseModel:
    def __init__(self, n, src, dst, k, d):
        self.n = n; self.src = np.asarray(src); self.dst = np.asarray(dst)
        self.k = np.asarray(k, float); self.d = np.asarray(d, float)
        self.A = sparse_state_matrix(n, self.src, self.dst, self.k, self.d)
        self._lu = None; self._luT = None

    def factor(self):
        t = time.perf_counter()
        M = sp.csc_matrix(-self.A)
        self._lu = spla.splu(M); self._luT = spla.splu(sp.csc_matrix(M.T))
        return time.perf_counter() - t

    def z(self, m0):
        return self._lu.solve(np.asarray(m0, float))

    def P(self, W):
        W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
        return np.column_stack([self._luT.solve(W[:, l]) for l in range(W.shape[1])])

    def edge_gradients(self, z, P):
        """dJ/dk_e = (P_dst - P_src) z_src for every edge and metric (O(nnz))."""
        return (P[self.dst] - P[self.src]) * z[self.src][:, None]

    def removal_gradients(self, z, P):
        return -P * z[:, None]

    def finite_edge_change(self, e, delta, z, P):
        """Exact Delta J (all metrics) for k_e -> k_e + delta (Sherman-Morrison; one solve)."""
        i, j = self.src[e], self.dst[e]
        u = np.zeros(self.n); u[j] = 1.0; u[i] = -1.0
        Ru = self._lu.solve(u)
        den = 1.0 - delta * Ru[i]
        if den <= 0:
            return np.full(P.shape[1], np.nan), den
        return delta * (P[j] - P[i]) * z[i] / den, den

    def rebuilt(self, e, delta):
        k2 = self.k.copy(); k2[e] = k2[e] + delta
        return SparseModel(self.n, self.src, self.dst, k2, self.d)

    # ------------------------------------------------------------ walk supports
    def km119(self, m0, w, max_states=2_000_000):
        """Exact monad / KinetiMotif-119 / long-walk split for (localized) m0."""
        n = self.n
        h = np.bincount(self.src, weights=self.k, minlength=n) + self.d
        Qd = defaultdict(dict)                        # Qd[u][x] = Q_xu
        out_nb = [[] for _ in range(n)]
        for s, t, kk in zip(self.src, self.dst, self.k):
            if kk > 0:
                Qd[s][t] = kk / h[s]; out_nb[s].append(t)
        w = np.asarray(w, float); c = w / h
        # g = c^T N  with  N = (I - Q)^{-1}  ->  (I - Q)^T g = c ; (I-Q) = (-A) H^{-1}
        # => g = (-A)^{-T} w = P (risk potential)
        g = self._luT.solve(w)          # N = H (-A)^{-1}  =>  g = c^T N = P
        table = km119_index()
        m0 = np.asarray(m0, float)
        level = defaultdict(lambda: defaultdict(float))
        for v in np.nonzero(m0)[0]:
            level[(frozenset([int(v)]), frozenset())][int(v)] += m0[v]
        classes = defaultdict(float); by_support = defaultdict(float); monad = 0.0
        big = 0.0; big_by_entry = defaultdict(float)
        cache = {}; nstates = 0
        while level:
            nxt = defaultdict(lambda: defaultdict(float))
            for (S, E), alpha in level.items():
                nstates += 1
                if nstates > max_states:
                    raise RuntimeError("too many support states")
                nodes = sorted(S); idx = {v: q for q, v in enumerate(nodes)}; s = len(nodes)
                QE = np.zeros((s, s))
                for (a, b) in E:
                    QE[idx[b], idx[a]] = Qd[a][b]
                beta = np.linalg.solve(np.eye(s) - QE, np.array([alpha.get(v, 0.0) for v in nodes]))
                term = float(c[nodes] @ beta)
                by_support[S] += term
                if not E:
                    monad += term
                else:
                    key = (S, E)
                    if key not in cache:
                        cache[key] = canonical([(idx[a], idx[b]) for (a, b) in E], s)
                    classes[table[cache[key]]["id"]] += term
                for u in nodes:
                    bu = beta[idx[u]]
                    if bu == 0.0:
                        continue
                    for x in out_nb[u]:
                        if (u, x) in E:
                            continue
                        wgt = bu * Qd[u][x]
                        if x not in S and s >= 4:
                            big += wgt * g[x]; big_by_entry[x] += wgt
                        else:
                            nxt[(S | {x}, E | {(u, x)})][x] += wgt
            level = nxt
        J = float(g @ m0)
        return {"J": J, "monad": monad, "classes": dict(classes), "big": float(big),
                "residual": J - monad - sum(classes.values()) - big, "n_states": nstates,
                "by_support": dict(by_support)}

    def scc(self):
        G = sp.csr_matrix((np.ones(len(self.src)), (self.src, self.dst)), shape=(self.n, self.n))
        ncomp, lab = connected_components(G, directed=True, connection="strong")
        return ncomp, lab

    def hypermotif(self, m0, w, dec, max_chain=6):
        """SCC-chain split of the long-walk remainder (sparse; chains aggregated
        exactly by (current SCC, compressed signature))."""
        n = self.n; w = np.asarray(w, float); m0 = np.asarray(m0, float)
        ncomp, lab = self.scc()
        members = defaultdict(list)
        for v in range(n):
            members[lab[v]].append(v)
        # condensation edges and topological order
        cs, cd = lab[self.src], lab[self.dst]
        mask = cs != cd
        cedges = defaultdict(set)
        for a, b in zip(cs[mask], cd[mask]):
            cedges[a].add(b)
        indeg = np.zeros(ncomp, int)
        for a, bs in cedges.items():
            for b in bs:
                indeg[b] += 1
        order = [c for c in range(ncomp) if indeg[c] == 0]; k = 0
        while k < len(order):
            for b in cedges.get(order[k], ()):
                indeg[b] -= 1
                if indeg[b] == 0:
                    order.append(b)
            k += 1
        pos = {c: q for q, c in enumerate(order)}
        A = self.A.tocsc()
        Rinv = {}
        def blockinv(cid):
            if cid not in Rinv:
                mem = members[cid]
                Rinv[cid] = np.linalg.inv(-A[mem][:, mem].toarray())
            return Rinv[cid]
        # state: (current scc, signature) -> vector on that scc
        def sig_of(nscc, ncyc, smax):
            return f"H[{min(nscc, max_chain)}{'+' if nscc > max_chain else ''} SCC|{min(ncyc, 3)}{'+' if ncyc > 3 else ''} cyclic|max {size_bin(smax)}]"
        state = defaultdict(lambda: None)
        chain_total = defaultdict(float)
        keyinfo = {}
        for cid in order:
            mem = members[cid]
            if np.any(m0[mem] != 0):
                x = blockinv(cid) @ m0[mem]
                key = (cid, 1, int(len(mem) > 1), len(mem))
                state[key] = x if state[key] is None else state[key] + x
        # process in topological order of current scc
        pending = sorted(state.keys(), key=lambda kk: pos[kk[0]])
        processed = set()
        from heapq import heappush, heappop
        heap = []
        for kk in pending:
            heappush(heap, (pos[kk[0]], kk))
        while heap:
            _, kk = heappop(heap)
            if kk in processed:
                continue
            processed.add(kk)
            cid, nscc, ncyc, smax = kk
            x = state[kk]; mem = members[cid]
            chain_total[(cid, sig_of(nscc, ncyc, smax))] += float(w[mem] @ x)
            for nb in cedges.get(cid, ()):
                memb = members[nb]
                y = blockinv(nb) @ (A[memb][:, mem].toarray() @ x)
                if not np.any(y != 0):
                    continue
                nk = (nb, min(nscc + 1, max_chain + 1), ncyc + int(len(memb) > 1), max(smax, len(memb)))
                state[nk] = y if state[nk] is None else state[nk] + y
                heappush(heap, (pos[nb], nk))
        # short walks by (terminal-scc, signature): signature of a support = its scc chain
        short = defaultdict(float)
        for S, val in dec["by_support"].items():
            cl = sorted({lab[v] for v in S}, key=lambda c_: pos[c_])
            sizes = [len(members[c_]) for c_ in cl]
            short[(cl[-1], sig_of(min(len(cl), max_chain + 1), sum(s > 1 for s in sizes), max(sizes)))] += val
        sig = defaultdict(float)
        for key, v in chain_total.items():
            sig[key[1]] += v - short.get(key, 0.0)
        return {"signatures": dict(sig), "n_scc": ncomp,
                "residual": dec["big"] - sum(sig.values()),
                "chain_total_residual": dec["J"] - sum(chain_total.values())}


def watershed(n_reaches, rng, branch=0.35):
    """Directed river network of reaches; each reach has 5 compartments:
    0 water, 1 suspended solids, 2 sediment, 3 biota, 4 groundwater cell."""
    parent = [-1]
    for r in range(1, n_reaches):
        parent.append(int(rng.integers(max(0, r - 1 - int(branch * 10)), r)))
    # flow goes from child (upstream, higher index) to parent (downstream); outlet = 0
    nc = 5; n = nc * n_reaches
    src, dst, k = [], [], []
    def add(a, b, val):
        src.append(a); dst.append(b); k.append(val)
    lu = lambda lo, hi: 10 ** rng.uniform(np.log10(lo), np.log10(hi))
    d = np.zeros(n)
    for r in range(n_reaches):
        W, SS, SED, B, GW = [nc * r + q for q in range(nc)]
        add(W, SS, lu(0.05, 0.5)); add(SS, W, lu(0.05, 0.5))
        add(SS, SED, lu(0.01, 0.2)); add(SED, W, lu(1e-4, 5e-3))
        add(W, B, lu(1e-3, 3e-2)); add(B, W, lu(5e-3, 0.1))
        add(W, GW, lu(1e-4, 5e-3)); add(GW, W, lu(1e-4, 5e-3))
        if parent[r] >= 0:
            p = parent[r]
            add(W, nc * p + 0, lu(0.2, 2.0)); add(SS, nc * p + 1, lu(0.05, 0.5)); add(GW, nc * p + 4, lu(1e-4, 2e-3))
        else:
            d[W] += lu(0.2, 2.0); d[GW] += lu(1e-4, 2e-3)
        d[W] += lu(1e-3, 3e-2)        # degradation / volatilisation
        d[SED] += lu(1e-5, 1e-3)      # burial / slow degradation
        d[B] += lu(1e-3, 1e-2)        # metabolism
    return SparseModel(n, src, dst, k, d), parent


def random_geometric(n, rng, radius=None):
    """Random geometric digraph on the unit square with log-uniform rates."""
    radius = radius or np.sqrt(6.0 / (np.pi * n))
    X = rng.random((n, 2))
    from scipy.spatial import cKDTree
    T = cKDTree(X)
    pairs = np.array(sorted(T.query_pairs(radius)))
    src, dst = [], []
    for a, b in pairs:
        u = rng.random()
        if u < 0.4:
            src += [a]; dst += [b]
        elif u < 0.8:
            src += [b]; dst += [a]
        else:
            src += [a, b]; dst += [b, a]
    k = 10 ** rng.uniform(-2, 0.5, len(src))
    d = 10 ** rng.uniform(-4, -3, n)                       # slow background degradation
    d += np.where(rng.random(n) < 0.3, 10 ** rng.uniform(-3, -1, n), 0.0)
    d[rng.choice(n, max(1, n // 50), replace=False)] += 0.5
    return SparseModel(n, src, dst, k, d)
