"""Interval type-2 fuzzy parameters and certified risk-gradient bounds.

Each uncertain rate is an interval type-2 triangular fuzzy number given by an
upper membership function (UMF) and a lower membership function (LMF).  The
alpha-cut of the UMF is the outer interval, the alpha-cut of the LMF the inner
interval (the footprint of uncertainty lies between them).  Membership grades
are possibility-type degrees and are *not* probabilities.

Certified outer bounds use the inverse-isotonicity of nonsingular M-matrices:
if M_lo <= M <= M_hi entrywise and M_lo, M_hi are nonsingular M-matrices, then
M_hi^{-1} <= M^{-1} <= M_lo^{-1}.  Applied to M = -A with correlated diagonal
entries handled conservatively this yields rigorous enclosures of R, P and the
edge risk gradients g_ij = P_j - P_i.
"""
from __future__ import annotations

import itertools

import numpy as np

__all__ = ["IT2TFN", "alpha_box", "outer_bounds", "inner_bounds", "classify", "is_nonsingular_M"]


class IT2TFN:
    """Interval type-2 triangular fuzzy number.
    UMF: triangle (a_u, b, c_u) with height 1;  LMF: triangle (a_l, b, c_l) with height h."""

    def __init__(self, b, spread_u, spread_l, h=0.8):
        if not (0 < spread_l <= spread_u < 1):
            raise ValueError("need 0 < spread_l <= spread_u < 1 (relative spreads)")
        self.b, self.su, self.sl, self.h = b, spread_u, spread_l, h

    def umf_cut(self, alpha):
        a, c = self.b * (1 - self.su), self.b * (1 + self.su)
        return a + alpha * (self.b - a), c - alpha * (c - self.b)

    def lmf_cut(self, alpha):
        if alpha > self.h:
            return None
        a, c = self.b * (1 - self.sl), self.b * (1 + self.sl)
        r = alpha / self.h
        return a + r * (self.b - a), c - r * (c - self.b)

    def membership(self, x):
        a, c = self.b * (1 - self.su), self.b * (1 + self.su)
        up = np.clip(np.minimum((x - a) / (self.b - a), (c - x) / (c - self.b)), 0, 1)
        a2, c2 = self.b * (1 - self.sl), self.b * (1 + self.sl)
        lo = self.h * np.clip(np.minimum((x - a2) / (self.b - a2), (c2 - x) / (c2 - self.b)), 0, 1)
        return lo, up


def alpha_box(K, d, fuzz_K, fuzz_d, alpha, which="umf"):
    """Return entrywise intervals (K_lo, K_hi, d_lo, d_hi) at level alpha."""
    K_lo, K_hi = K.copy(), K.copy(); d_lo, d_hi = d.copy(), d.copy()
    for (i, j), f in fuzz_K.items():
        cut = f.umf_cut(alpha) if which == "umf" else f.lmf_cut(alpha)
        if cut is not None:
            K_lo[i, j], K_hi[i, j] = cut
    for i, f in fuzz_d.items():
        cut = f.umf_cut(alpha) if which == "umf" else f.lmf_cut(alpha)
        if cut is not None:
            d_lo[i], d_hi[i] = cut
    return K_lo, K_hi, d_lo, d_hi


def is_nonsingular_M(M):
    off = M - np.diag(np.diag(M))
    if np.any(off > 1e-15):
        return False
    try:
        return bool(np.all(np.linalg.inv(M) >= -1e-12)) and np.min(np.linalg.eigvals(M).real) > 0
    except np.linalg.LinAlgError:
        return False


def outer_bounds(K_lo, K_hi, d_lo, d_hi, W):
    """Rigorous enclosure of P = R^T W and g_ij = P_j - P_i (None if the M-matrix
    condition fails for the relaxed lower matrix)."""
    n = K_lo.shape[0]
    M_lo = -K_hi.T.copy(); M_lo[np.diag_indices(n)] = K_lo.sum(1) + d_lo
    M_hi = -K_lo.T.copy(); M_hi[np.diag_indices(n)] = K_hi.sum(1) + d_hi
    if not (is_nonsingular_M(M_lo) and is_nonsingular_M(M_hi)):
        return None
    R_hi = np.linalg.inv(M_lo); R_lo = np.linalg.inv(M_hi)
    W = np.asarray(W, float)
    P_lo, P_hi = R_lo.T @ W, R_hi.T @ W
    g_lo = P_lo[None, :, :] - P_hi[:, None, :]   # g_lo[i, j, l] = P_lo[j] - P_hi[i]
    g_hi = P_hi[None, :, :] - P_lo[:, None, :]
    return {"R_lo": R_lo, "R_hi": R_hi, "P_lo": P_lo, "P_hi": P_hi, "g_lo": g_lo, "g_hi": g_hi}


def inner_bounds(K_lo, K_hi, d_lo, d_hi, W, rng, n_samples=200, vertices=True, max_vertex_dim=12):
    """Inner (attained) range of g by vertex enumeration (when small) plus sampling."""
    from .kinetics import risk_potential, state_matrix
    idxK = list(zip(*np.nonzero(K_hi - K_lo)))
    idxd = list(np.nonzero(d_hi - d_lo)[0])
    dim = len(idxK) + len(idxd)
    pts = []
    if vertices and dim <= max_vertex_dim:
        for bits in itertools.product([0, 1], repeat=dim):
            pts.append(bits)
    for _ in range(n_samples):
        pts.append(rng.random(dim))
    g_min = g_max = None
    for p in pts:
        K = K_lo.copy(); d = d_lo.copy()
        for k, (i, j) in enumerate(idxK):
            K[i, j] = K_lo[i, j] + p[k] * (K_hi[i, j] - K_lo[i, j])
        for k, i in enumerate(idxd):
            d[i] = d_lo[i] + p[len(idxK) + k] * (d_hi[i] - d_lo[i])
        P = risk_potential(state_matrix(K, d), W)
        g = P[None, :, :] - P[:, None, :]
        g_min = g if g_min is None else np.minimum(g_min, g)
        g_max = g if g_max is None else np.maximum(g_max, g)
    return g_min, g_max


def classify(g_lo, g_hi, edges):
    """Robust class of strengthening edge i->j under all risk metrics:
    safe (all g_hi < 0), harmful (all g_lo > 0), paradoxical (some certified
    decrease and some certified increase), uncertain otherwise."""
    out = {}
    for (i, j) in edges:
        lo, hi = g_lo[i, j], g_hi[i, j]
        if np.all(hi < 0):
            out[(i, j)] = "guaranteed safe"
        elif np.all(lo > 0):
            out[(i, j)] = "guaranteed harmful"
        elif np.any(hi < 0) and np.any(lo > 0):
            out[(i, j)] = "guaranteed paradoxical"
        else:
            out[(i, j)] = "uncertain"
    return out


# ---------------------------------------------------------------------------
# v1.1: exact componentwise potential ranges by robust policy iteration
# ---------------------------------------------------------------------------
# The uncertain parameters of compartment i (its outgoing transfers K[i, :] and
# its removal d[i]) enter only the i-th row of the potential equation
#     P_i (d_i + sum_j K_ij) = w_i + sum_j K_ij P_j .
# The box is therefore rectangular per compartment, exactly as in a robust
# Markov decision process with (s, a)-rectangular ambiguity, and the supremum
# (infimum) of every P_i over the box is attained simultaneously for all i by
# one vertex parameter choice.  Howard policy iteration finds that vertex in
# finitely many steps; the bounds are exact (attained), not outer enclosures,
# provided every parameter choice in the box is Hurwitz.

def _node_opt(w_i, lo, hi, dlo, dhi, P, maximize, tol=0.0):
    """argmax / argmin over the box of (w_i + sum x_j P_j) / (d + sum x_j) (Dinkelbach).
    Ties within tol keep the lower endpoint (prevents round-off cycling)."""
    x = lo.copy(); d = dlo if maximize else dhi
    R = (w_i + x @ P) / (d + x.sum()) if d + x.sum() > 0 else np.inf
    for _ in range(4 * len(P) + 5):
        if maximize:
            xn = np.where(P > R + tol, hi, lo); dn = dlo
        else:
            xn = np.where(P < R - tol, hi, lo); dn = dhi
        den = dn + xn.sum()
        Rn = (w_i + xn @ P) / den if den > 0 else np.inf
        if np.array_equal(xn, x) and dn == d:
            break
        x, d, R = xn, dn, Rn
    return x, d


def potential_range(K_lo, K_hi, d_lo, d_hi, w, maximize=True, max_iter=200):
    """Exact sup (maximize=True) or inf of every risk potential over the box,
    and the vertex (K, d) attaining it."""
    from .kinetics import state_matrix
    n = K_lo.shape[0]; w = np.asarray(w, float)
    K = K_lo.copy() if not maximize else K_hi.copy()
    d = d_lo.copy() if maximize else d_hi.copy()
    P = None
    for it in range(max_iter):
        A = state_matrix(K, d)
        if np.max(np.linalg.eigvals(A).real) >= 0:
            raise ValueError("a vertex of the box is not Hurwitz; the box is too wide")
        P_new = np.maximum(np.linalg.solve(-A.T, w), 0.0)
        tol = 1e-11 * max(P_new.max(), 1e-300)
        Kn = K.copy(); dn = d.copy()
        for i in range(n):
            x, di = _node_opt(w[i], K_lo[i], K_hi[i], d_lo[i], d_hi[i], P_new, maximize, tol)
            Kn[i] = x; Kn[i, i] = 0.0; dn[i] = di
        if (np.array_equal(Kn, K) and np.array_equal(dn, d)) or (
                P is not None and np.max(np.abs(P_new - P)) <= tol):
            return P_new, (K, d), it + 1
        K, d, P = Kn, dn, P_new
    raise RuntimeError("robust policy iteration did not converge; no certificate issued")


def exact_potential_bounds(K_lo, K_hi, d_lo, d_hi, W):
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    lo = np.column_stack([potential_range(K_lo, K_hi, d_lo, d_hi, W[:, l], maximize=False)[0] for l in range(W.shape[1])])
    hi = np.column_stack([potential_range(K_lo, K_hi, d_lo, d_hi, W[:, l], maximize=True)[0] for l in range(W.shape[1])])
    return lo, hi


def sign_certify(K_lo, K_hi, d_lo, d_hi, W, edges, rng=None, max_split=64, n_witness=150):
    """Robust sign of strengthening each edge i->j for each metric.
    Returns dict edge -> list over metrics of one of
      'safe' (P_j < P_i on the whole box, certified), 'harmful' (certified),
      'indefinite' (both signs attained: witnesses found), 'unresolved'.
    Certification: exact componentwise potential ranges on the box and on
    sub-boxes obtained by bisecting the most influential parameter (up to
    max_split sub-boxes per edge and metric)."""
    from .kinetics import risk_potential, state_matrix
    rng = rng or np.random.default_rng(0)
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    L = W.shape[1]
    lo0, hi0 = exact_potential_bounds(K_lo, K_hi, d_lo, d_hi, W)
    # witnesses: random interior points and the extremal vertices
    wit = []
    for _ in range(n_witness):
        u = rng.random(K_lo.shape); v = rng.random(len(d_lo))
        Kp = K_lo + u * (K_hi - K_lo); dp = d_lo + v * (d_hi - d_lo)
        wit.append(risk_potential(state_matrix(Kp, dp), W))
    for l in range(L):
        for mx in (True, False):
            _, (Kv, dv), _ = potential_range(K_lo, K_hi, d_lo, d_hi, W[:, l], maximize=mx)
            wit.append(risk_potential(state_matrix(Kv, dv), W))
    wit = np.array(wit)                         # (samples, n, L)
    params = [("K", i, j) for i, j in zip(*np.nonzero(K_hi - K_lo))] + [("d", i, None) for i in np.nonzero(d_hi - d_lo)[0]]
    out = {}
    stats = {"certified_first_pass": 0, "certified_by_split": 0, "indefinite": 0, "unresolved": 0}
    for (i, j) in edges:
        res = []
        for l in range(L):
            if lo0[j, l] > hi0[i, l]:
                res.append("harmful"); stats["certified_first_pass"] += 1; continue
            if hi0[j, l] < lo0[i, l]:
                res.append("safe"); stats["certified_first_pass"] += 1; continue
            g = wit[:, j, l] - wit[:, i, l]
            if g.max() > 0 and g.min() < 0:
                res.append("indefinite"); stats["indefinite"] += 1; continue
            target = "harmful" if g.min() > 0 else "safe"
            boxes = [(K_lo.copy(), K_hi.copy(), d_lo.copy(), d_hi.copy())]
            ok = True; nbox = 0
            while boxes and ok:
                kl, kh, dl, dh = boxes.pop()
                lo_b, hi_b = exact_potential_bounds(kl, kh, dl, dh, W[:, [l]])
                if (target == "harmful" and lo_b[j, 0] > hi_b[i, 0]) or (target == "safe" and hi_b[j, 0] < lo_b[i, 0]):
                    continue
                nbox += 1
                if nbox > max_split:
                    ok = False; break
                # bisect the widest relative parameter
                best, bw = None, -1
                for (t, a, b) in params:
                    wdt = (kh[a, b] - kl[a, b]) / max(kh[a, b], 1e-300) if t == "K" else (dh[a] - dl[a]) / max(dh[a], 1e-300)
                    if wdt > bw:
                        best, bw = (t, a, b), wdt
                t, a, b = best
                for half in (0, 1):
                    k2l, k2h, d2l, d2h = kl.copy(), kh.copy(), dl.copy(), dh.copy()
                    if t == "K":
                        mid = 0.5 * (kl[a, b] + kh[a, b])
                        (k2h if half == 0 else k2l)[a, b] = mid
                    else:
                        mid = 0.5 * (dl[a] + dh[a])
                        (d2h if half == 0 else d2l)[a] = mid
                    boxes.append((k2l, k2h, d2l, d2h))
            if ok:
                res.append(target); stats["certified_by_split"] += 1
            else:
                res.append("unresolved"); stats["unresolved"] += 1
        out[(i, j)] = res
    return out, stats, (lo0, hi0)


def robust_class(signs):
    """Combine per-metric robust signs into the four EIX classes."""
    if all(s == "safe" for s in signs):
        return "guaranteed safe"
    if all(s == "harmful" for s in signs):
        return "guaranteed harmful"
    if "safe" in signs and "harmful" in signs:
        return "guaranteed paradoxical"
    if "indefinite" in signs and "unresolved" not in signs:
        return "sign-indefinite"
    return "uncertain"
