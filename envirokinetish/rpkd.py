"""Risk-Preserving Kinetic Distillation (RPKD).

Two reductions of a linear compartmental model  m' = A m  (A Metzler, Hurwitz).

1. Exact RPKD (Schur-complement distillation).  For a retained set S and an
   eliminated set E,
        A_red = A_SS + A_SE (-A_EE)^{-1} A_ES               (Metzler, Hurwitz)
        m_red = m_S  + A_SE (-A_EE)^{-1} m_E                 (>= 0)
        w_red = w_S  + A_ES^T (-A_EE)^{-T} w_E               (>= 0)
        J0    = w_E^T (-A_EE)^{-1} m_E                       (constant)
   Then  J = w_red^T (-A_red)^{-1} m_red + J0  exactly, the reduced potential
   equals the full potential restricted to S, z_red = z_S, and therefore every
   first-order and every finite intervention supported on S (transfers between
   retained compartments, removals of retained compartments) has exactly the
   same effect, the same sign and the same attribution in the reduced model.
   The time course is NOT preserved: the eliminated compartments become a
   memory kernel (see memory.py), which RPKD reports separately.

2. Certified approximate RPKD (potential-guided lumping).  Compartments are
   aggregated into groups (L: groups x n indicator, D: n x groups distribution
   with L D = I).  The lumped model gives an approximation z~ = D z_r.  Because
   -A is a nonsingular M-matrix, any vector g with (-A) g > 0 yields certified
   two-sided bounds from matrix-vector products only:
        z_lo = z~ - tau_lo g <= z <= z~ + tau_hi g = z_hi ,
   tau_hi = max_i (r_i)^+ / ((-A)g)_i,  tau_lo = max_i (-r_i)^+ / ((-A)g)_i,
   r = m0 - (-A) z~.  The same construction applied to the transposed system
   bounds the risk potentials, and hence certifies the sign of every edge
   intervention (P_j - P_i) whenever the potential intervals separate.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .kinetics import is_stable, state_matrix

__all__ = ["schur_distill", "reduced_rates", "lump", "certified_bounds",
           "structural_groups"]


def _solve(M, B):
    if sp.issparse(M):
        lu = spla.splu(sp.csc_matrix(M))
        B = np.asarray(B.todense()) if sp.issparse(B) else np.asarray(B)
        return lu.solve(B) if B.ndim == 2 else lu.solve(B)
    return np.linalg.solve(M, np.asarray(B.todense()) if sp.issparse(B) else B)


def schur_distill(A, m0, W, keep):
    """Exact RPKD.  A may be dense or scipy.sparse.  W: n or n x L.
    Returns A_red (dense |S|x|S|), m_red, W_red, J0 (per metric), S, E."""
    n = A.shape[0]
    if not sp.issparse(A) and not is_stable(A):
        raise ValueError("operator is not Hurwitz (a closed reservoir without removal?); RPKD needs finite risks")
    S = np.array(sorted(set(int(i) for i in keep)))
    E = np.array(sorted(set(range(n)) - set(S.tolist())))
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    m0 = np.asarray(m0, float)
    if sp.issparse(A):
        A = sp.csr_matrix(A)
        ASS = A[S][:, S].toarray(); ASE = A[S][:, E]; AES = A[E][:, S]; AEE = A[E][:, E]
        Minv_AES = _solve(-AEE, AES.toarray())                  # (-A_EE)^{-1} A_ES
        Minv_mE = _solve(-AEE, m0[E])
        MinvT_wE = _solve((-AEE).T, W[E])
        A_red = ASS + np.asarray(ASE @ Minv_AES)
        m_red = m0[S] + np.asarray(ASE @ Minv_mE).ravel()
        W_red = W[S] + np.asarray(AES.T @ MinvT_wE)
    else:
        ASS = A[np.ix_(S, S)]; ASE = A[np.ix_(S, E)]; AES = A[np.ix_(E, S)]; AEE = A[np.ix_(E, E)]
        if len(E):
            Minv_AES = np.linalg.solve(-AEE, AES); Minv_mE = np.linalg.solve(-AEE, m0[E])
            MinvT_wE = np.linalg.solve(-AEE.T, W[E])
            A_red = ASS + ASE @ Minv_AES
            m_red = m0[S] + ASE @ Minv_mE
            W_red = W[S] + AES.T @ MinvT_wE
        else:
            A_red, m_red, W_red, Minv_mE = ASS.copy(), m0[S].copy(), W[S].copy(), np.zeros(0)
    J0 = (W[E].T @ Minv_mE) if len(E) else np.zeros(W.shape[1])
    # clean round-off: off-diagonal of a Schur complement of an M-matrix is <= 0 in -A_red
    off = ~np.eye(len(S), dtype=bool)
    A_red[off] = np.maximum(A_red[off], 0.0)
    return {"A_red": A_red, "m_red": np.maximum(m_red, 0.0), "W_red": np.maximum(W_red, 0.0),
            "J0": np.atleast_1d(J0), "S": S, "E": E}


def reduced_rates(A_red):
    """Translate a reduced operator back into transfer rates and removal rates."""
    K = A_red.T.copy(); np.fill_diagonal(K, 0.0)
    d = -A_red.sum(0)
    return K, np.maximum(d, 0.0)


def lump(A, m0, W, groups, dist=None):
    """Aggregate compartments.  groups: length-n integer labels 0..G-1.
    dist: within-group distribution weights (default uniform).  Returns reduced
    (A_r, m_r, W_r, L, D)."""
    groups = np.asarray(groups); n = len(groups); G = groups.max() + 1
    L = sp.csr_matrix((np.ones(n), (groups, np.arange(n))), shape=(G, n))
    if dist is None:
        dist = np.ones(n)
    dist = np.asarray(dist, float) + 1e-300
    tot = np.bincount(groups, weights=dist, minlength=G)
    D = sp.csr_matrix((dist / tot[groups], (np.arange(n), groups)), shape=(n, G))
    A_s = sp.csr_matrix(A) if not sp.issparse(A) else A
    A_r = np.asarray((L @ A_s @ D).todense())
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    m_r = L @ np.asarray(m0, float)
    W_r = np.asarray(D.T @ W)
    return A_r, m_r, W_r, L, D


def _positive_direction(Mop, g0, sweeps=30):
    """Return g >= 0 with (M g) > 0, verified by one matrix-vector product.
    Candidates: g0 improved by Jacobi sweeps on M g = 1; if that fails, an
    ILU-preconditioned GMRES solution of M g = 1 at loose and then tighter
    tolerance.  How g is found does not matter for rigour: only the verified
    inequality M g > 0 is used."""
    M = sp.csr_matrix(Mop) if not sp.issparse(Mop) else Mop.tocsr()
    diag = M.diagonal()
    g = np.maximum(np.asarray(g0, float), 0.0)
    one = np.ones(M.shape[0])
    for k in range(sweeps + 1):
        Mg = M @ g
        if np.all(Mg > 0):
            return g, Mg, ("jacobi", k)
        g = np.maximum(g + (one - Mg) / diag, 0.0)
    try:
        ilu = spla.spilu(sp.csc_matrix(M), drop_tol=1e-4, fill_factor=10)
        pre = spla.LinearOperator(M.shape, ilu.solve)
        for tol in (1e-3, 1e-6, 1e-10):
            g, _ = spla.gmres(M, one, x0=np.maximum(np.asarray(g0, float), 0), M=pre, rtol=tol,
                              restart=50, maxiter=200)
            g = np.maximum(g, 0.0)
            Mg = M @ g
            if np.all(Mg > 0):
                return g, Mg, ("ilu-gmres", tol)
    except Exception:
        pass
    return None, None, ("failed", None)


def certified_bounds(Mop, b, x_approx, g_guess):
    """Two-sided certified bounds on x = M^{-1} b for a nonsingular M-matrix M,
    using only matrix-vector products.  Returns (x_lo, x_hi, info)."""
    g, Mg, sweeps = _positive_direction(Mop, g_guess)
    if g is None:
        return None, None, {"ok": False}
    M = sp.csr_matrix(Mop) if not sp.issparse(Mop) else Mop
    r = np.asarray(b, float) - M @ x_approx
    tau_hi = float(np.max(np.maximum(r, 0) / Mg)); tau_lo = float(np.max(np.maximum(-r, 0) / Mg))
    return x_approx - tau_lo * g, x_approx + tau_hi * g, {"ok": True, "jacobi_sweeps": sweeps,
                                                       "tau_lo": tau_lo, "tau_hi": tau_hi}


def structural_groups(A, n_groups, keep=(), seed=0):
    """Structure-only grouping (no potentials): spectral-like coarsening by
    breadth-first blocks from the retained compartments."""
    from scipy.sparse.csgraph import breadth_first_order
    n = A.shape[0]
    G = sp.csr_matrix(abs(sp.csr_matrix(A)) if sp.issparse(A) else np.abs(A))
    G = ((G + G.T) > 0).astype(float)
    start = int(sorted(keep)[0]) if len(keep) else 0
    order, _ = breadth_first_order(G, start, directed=False)
    rest = [i for i in range(n) if i not in set(order.tolist())]
    order = list(order) + rest
    keep = set(int(k) for k in keep)
    lab = -np.ones(n, int)
    for g, k in enumerate(sorted(keep)):
        lab[k] = g
    free = [i for i in order if i not in keep]
    nfree = max(n_groups - len(keep), 1)
    for r, i in enumerate(free):
        lab[i] = len(keep) + min(r * nfree // max(len(free), 1), nfree - 1)
    return lab


# ---------------------------------------------------------------------------
# RPKD-L: certified approximate distillation by truncated regular splitting
# ---------------------------------------------------------------------------
# -A_EE = M_b - N_b with M_b = block diagonal of -A_EE over strongly connected
# components of E (M_b^{-1} >= 0) and N_b >= 0 the inter-component transfers is
# a regular splitting of a nonsingular M-matrix, so the partial sums
#     S_L = sum_{k<L} (M_b^{-1} N_b)^k M_b^{-1}
# increase monotonically to (-A_EE)^{-1}.  Replacing (-A_EE)^{-1} by S_L in the
# Schur formulas gives A_red^L, m_red^L, w_red^L, J0^L that are all entrywise
# below their exact values, with -A_red^L >= -A_red, hence a reduced risk J^L that
# is a certified LOWER bound and increases monotonically with L.  Pathways that
# cross more than L eliminated components are what is discarded.  If the
# condensation of E is acyclic with longest path < L, S_L is exact.  A certified
# UPPER bound follows from the residual of the reconstructed full solution and a
# verified positive direction (certified_bounds).

def _scc_blocks(A_EE, max_block=400):
    from scipy.sparse.csgraph import connected_components
    G = (sp.csr_matrix(A_EE) != 0).astype(float)
    G.setdiag(0); G.eliminate_zeros()
    nc, lab = connected_components(G, directed=True, connection="strong")
    sizes = np.bincount(lab, minlength=nc)
    # split oversize components into singletons (point splitting there)
    if sizes.max() > max_block:
        big = np.isin(lab, np.nonzero(sizes > max_block)[0])
        nxt = nc
        for v in np.nonzero(big)[0]:
            lab[v] = nxt; nxt += 1
        _, lab = np.unique(lab, return_inverse=True)
    return lab


def _block_solver(Mneg, lab):
    """Return function y -> M_b^{-1} y (M_b block diagonal part of Mneg)."""
    M = sp.csr_matrix(Mneg)
    nb = lab.max() + 1
    blocks = [np.nonzero(lab == b)[0] for b in range(nb)]
    invs = [np.linalg.inv(M[idx][:, idx].toarray()) if len(idx) > 1 else 1.0 / M[idx[0], idx[0]] for idx in blocks]
    rows = []; cols = []; vals = []
    for idx, Inv in zip(blocks, invs):
        if np.isscalar(Inv):
            rows.append(idx); cols.append(idx); vals.append(np.array([Inv]))
        else:
            r, c = np.meshgrid(idx, idx, indexing="ij")
            rows.append(r.ravel()); cols.append(c.ravel()); vals.append(Inv.ravel())
    Minv = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=M.shape)
    # off-block part N_b = M_b - Mneg  (>= 0)
    same = lab[M.tocoo().row] == lab[M.tocoo().col]
    C = M.tocoo()
    Nb = sp.csr_matrix((-C.data[~same], (C.row[~same], C.col[~same])), shape=M.shape)
    return Minv, Nb


def truncated_distill(A, m0, W, keep, L, max_block=400, tol_stop=0.0):
    """RPKD-L.  Returns the reduced quantities with S_L in place of (-A_EE)^{-1},
    the lower bound J^L, and the number of terms actually used (stops early when
    the series terminates exactly)."""
    A = sp.csr_matrix(A)
    n = A.shape[0]
    S = np.array(sorted(set(int(i) for i in keep))); E = np.array(sorted(set(range(n)) - set(S.tolist())))
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    m0 = np.asarray(m0, float)
    ASS = A[S][:, S].toarray(); ASE = A[S][:, E]; AES = A[E][:, S]; AEE = A[E][:, E]
    lab = _scc_blocks(AEE, max_block)
    Minv, Nb = _block_solver(-AEE, lab)
    Y = np.column_stack([AES.toarray(), m0[E]])          # right-hand sides for S_L Y
    X = Minv @ Y; acc = X.copy(); used = 1
    YT = W[E]; XT = Minv.T @ YT; accT = XT.copy()
    for k in range(1, L):
        X = Minv @ (Nb @ X); XT = Minv.T @ (Nb.T @ XT)
        if not np.any(X) and not np.any(XT):
            break
        acc += X; accT += XT; used += 1
    SY = acc; SYT = accT
    A_red = ASS + np.asarray(ASE @ SY[:, :len(S)])
    m_red = m0[S] + np.asarray(ASE @ SY[:, len(S)]).ravel()
    W_red = W[S] + np.asarray(AES.T @ SYT)
    J0 = W[E].T @ SY[:, len(S)]
    off = ~np.eye(len(S), dtype=bool); A_red[off] = np.maximum(A_red[off], 0.0)
    zS = np.linalg.solve(-A_red, m_red)
    J_low = W_red.T @ zS + J0
    # reconstruction of the full cumulative burden for the certified upper bound
    zE = SY[:, len(S)] + SY[:, :len(S)] @ zS
    zt = np.zeros(n); zt[S] = zS; zt[E] = zE
    return {"A_red": A_red, "m_red": m_red, "W_red": W_red, "J0": J0, "J_low": J_low, "z_tilde": zt,
            "terms": used, "n_blocks": int(lab.max() + 1), "S": S, "E": E}


def rpkd_L_certificate(A, m0, W, keep, L, max_block=400):
    out = truncated_distill(A, m0, W, keep, L, max_block)
    A = sp.csr_matrix(A)
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    zt = out["z_tilde"]
    lo, hi, info = certified_bounds(-A, m0, zt, np.maximum(zt, 1e-12 * max(zt.max(), 1e-300)))
    out["cert_ok"] = info["ok"]
    if info["ok"]:
        out["J_hi"] = W.T @ hi
        out["J_lo_resid"] = W.T @ lo
    return out


# ---------------------------------------------------------------------------
# RPKD-M: memory-preserving (dynamic) distillation by moment matching
# ---------------------------------------------------------------------------
# The eliminated subsystem acts on the retained compartments through the memory
# kernel H(t) = A_SE exp(A_EE t) A_ES (plus the release of m_E).  RPKD-M replaces
# it by r hidden memory states obtained by Galerkin projection of A_EE onto the
# block Krylov space  span{A_EE^{-1}B, ..., A_EE^{-k}B},  B = [A_ES, m_E],
# orthonormal in the inner product <u, v>_D = u^T D_E v, where D = diag(y / x),
# x = (-A)^{-1} 1, y = (-A)^{-T} 1 is a diagonal Lyapunov scaling of the FULL
# operator (D A + A^T D is negative definite because -A is a nonsingular
# M-matrix).  The reduced operator is similar to the D-orthogonal Galerkin
# projection of A onto blkdiag(I_S, V), hence Hurwitz (stability guaranteed).  Because A_EE^{-1}B lies in the space, the
# first k moments of the kernel are matched; the zeroth moment gives exact
# integrated risks, exact retained potentials and exact effects of every
# intervention supported on S, as in exact RPKD.  Hidden states are not
# compartments and need not be nonnegative.

def _diag_lyapunov(AEE):
    x = np.linalg.solve(-AEE, np.ones(AEE.shape[0]))
    y = np.linalg.solve(-AEE.T, np.ones(AEE.shape[0]))
    return y / x


def dynamic_distill(A, m0, W, keep, k_moments=2, tol=1e-12):
    A = A.toarray() if sp.issparse(A) else np.asarray(A, float)
    n = A.shape[0]
    S = np.array(sorted(set(int(i) for i in keep))); E = np.array(sorted(set(range(n)) - set(S.tolist())))
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    m0 = np.asarray(m0, float)
    ASS = A[np.ix_(S, S)]; ASE = A[np.ix_(S, E)]; AES = A[np.ix_(E, S)]; AEE = A[np.ix_(E, E)]
    if len(E) == 0:
        return {"A_r": ASS, "m_r": m0[S], "W_r": W[S], "r": 0, "S": S, "E": E, "V": np.zeros((0, 0))}
    Dfull = _diag_lyapunov(A)
    Dg = Dfull[E]
    lyap = Dfull[:, None] * A + (Dfull[:, None] * A).T
    lyap_max = float(np.max(np.linalg.eigvalsh(0.5 * (lyap + lyap.T))))
    B = np.column_stack([AES, m0[E]])
    blocks = []; X = B
    for _ in range(k_moments):
        X = np.linalg.solve(AEE, X); blocks.append(X)
    K = np.column_stack(blocks)
    sq = np.sqrt(Dg)
    U, sv, _ = np.linalg.svd(sq[:, None] * K, full_matrices=False)
    r = int(np.sum(sv > tol * sv[0])) if sv.size and sv[0] > 0 else 0
    Q = U[:, :r]
    V = Q / sq[:, None]                       # V^T D V = I
    Ah = V.T @ (Dg[:, None] * AEE) @ V
    Bh = V.T @ (Dg[:, None] * AES)
    bh0 = V.T @ (Dg * m0[E])
    Ch = ASE @ V
    A_r = np.block([[ASS, Ch], [Bh, Ah]])
    m_r = np.r_[m0[S], bh0]
    W_r = np.vstack([W[S], V.T @ W[E]])
    return {"A_r": A_r, "m_r": m_r, "W_r": W_r, "r": r, "S": S, "E": E, "V": V,
            "lyap_max_eig": lyap_max, "hidden_hurwitz": bool(np.max(np.linalg.eigvals(Ah).real) < 0)}


def targeted_bounds(Mop, b, x_approx, rtol=1e-10, max_tries=4):
    """Tighter certificate (Lemma S30 with targeted directions): find g, h >= 0
    with M g >= r^+ and M h >= r^- (r = b - M x_approx), verified by one
    matrix-vector product each, using ILU-preconditioned GMRES solutions of
    M g = r^+ + eps (eps a small positive slack).  Then x_approx - h <= x <=
    x_approx + g.  Rigour rests only on the verified inequalities."""
    M = sp.csr_matrix(Mop) if not sp.issparse(Mop) else Mop.tocsr()
    r = np.asarray(b, float) - M @ x_approx
    ilu = spla.spilu(sp.csc_matrix(M), drop_tol=1e-5, fill_factor=20)
    pre = spla.LinearOperator(M.shape, ilu.solve)
    out = []
    for target in (np.maximum(r, 0.0), np.maximum(-r, 0.0)):
        if not np.any(target > 0):
            out.append(np.zeros_like(target)); continue
        eps = 1e-8 * target.max()
        ok = None
        for t in range(max_tries):
            rhs = target + eps
            g, _ = spla.gmres(M, rhs, M=pre, rtol=rtol, restart=100, maxiter=500)
            g = np.maximum(g, 0.0)
            if np.all(M @ g >= target):
                ok = g; break
            eps *= 100
        if ok is None:
            return None, None, {"ok": False}
        out.append(ok)
    g, h = out
    return x_approx - h, x_approx + g, {"ok": True}


def rpkd_L_certificate_tight(A, m0, W, keep, L, max_block=400):
    out = truncated_distill(A, m0, W, keep, L, max_block)
    A = sp.csr_matrix(A)
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    lo, hi, info = targeted_bounds(-A, m0, out["z_tilde"])
    out["cert_ok"] = info["ok"]
    if info["ok"]:
        out["J_hi"] = W.T @ hi; out["J_lo_cert"] = np.maximum(W.T @ lo, out["J_low"])
    return out
