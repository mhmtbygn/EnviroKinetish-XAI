"""Linear compartmental kinetics on directed environmental graphs.

Convention
----------
``K[i, j]`` is the first-order transfer rate constant (1/time) from compartment i
to compartment j (edge i -> j).  ``d[i]`` is the genuine removal rate constant
(degradation, burial, export) of compartment i.  The state matrix is

    A[j, i] = K[i, j]                  (j != i)
    A[i, i] = -(sum_j K[i, j] + d[i])

so that dm/dt = A m + q.  A is Metzler, its column sums equal -d (mass conservation
up to genuine removal).  The resolvent is R = (-A)^{-1}.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve

__all__ = [
    "state_matrix", "is_metzler", "spectral_abscissa", "is_stable", "resolvent",
    "cumulative_mass", "risk", "risk_potential", "edge_list", "edge_sensitivity",
    "removal_sensitivity", "finite_edge_change", "woodbury_change", "edge_operator",
    "exact_attribution", "simulate", "finite_horizon_resolvent", "mass_balance_error",
    "decompose", "pure_removal_check",
]


def state_matrix(K: np.ndarray, d: np.ndarray) -> np.ndarray:
    K = np.asarray(K, float)
    d = np.asarray(d, float)
    if np.any(K < 0) or np.any(d < 0):
        raise ValueError("rate constants must be nonnegative")
    if np.any(np.diag(K) != 0):
        raise ValueError("self-transfer K[i,i] must be zero")
    A = K.T.copy()
    A[np.diag_indices_from(A)] = -(K.sum(axis=1) + d)
    return A


def is_metzler(A: np.ndarray, tol: float = 0.0) -> bool:
    off = A - np.diag(np.diag(A))
    return bool(np.all(off >= -tol))


def spectral_abscissa(A: np.ndarray) -> float:
    return float(np.max(np.linalg.eigvals(A).real))


def is_stable(A: np.ndarray) -> bool:
    return spectral_abscissa(A) < 0


def resolvent(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    return solve(-A, np.eye(n))


def cumulative_mass(A, m0, q=None):
    """z = int_0^inf m dt = R (m0 + Q) where Q = int q dt (integrable inputs)."""
    R = resolvent(A)
    src = np.asarray(m0, float) + (0 if q is None else np.asarray(q, float))
    return R @ src


def risk(A, m0, w):
    return float(np.asarray(w) @ cumulative_mass(A, m0))


def risk_potential(A, W):
    """P = R^T W.  P[i, l] = risk l accumulated from a unit mass placed in i."""
    return resolvent(A).T @ np.asarray(W, float)


def edge_list(K):
    i, j = np.nonzero(K)
    return list(zip(i.tolist(), j.tolist()))


def edge_operator(n, i, j):
    """B_e = (e_j - e_i) e_i^T  (dA/dK[i,j])."""
    B = np.zeros((n, n))
    B[j, i] += 1.0
    B[i, i] -= 1.0
    return B


def edge_sensitivity(A, m0, W, edges=None):
    """dJ_l/dK[i,j] = (P[j,l]-P[i,l]) (R m0)_i for every edge (exact, autonomous)."""
    R = resolvent(A)
    W2 = np.asarray(W, float)
    P = R.T @ (W2 if W2.ndim == 2 else W2[:, None])
    z = R @ np.asarray(m0, float)
    n = A.shape[0]
    if edges is None:
        edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    S = np.array([(P[j] - P[i]) * z[i] for i, j in edges])
    return S, edges


def removal_sensitivity(A, m0, W):
    """dJ_l/dd_i = -P[i,l] (R m0)_i  (always <= 0)."""
    R = resolvent(A)
    P = R.T @ (np.asarray(W, float) if np.ndim(W) == 2 else np.asarray(W, float)[:, None])
    z = R @ np.asarray(m0, float)
    return -(P * z[:, None])


def finite_edge_change(A, m0, w, i, j, delta):
    """Exact Delta J for K[i,j] -> K[i,j] + delta (Sherman-Morrison).

    Returns (dJ, denominator).  The denominator equals det(-A')/det(-A) (matrix
    determinant lemma); the formula is valid while it stays positive, which for
    physically feasible delta >= -K[i,j] is equivalent to A' remaining Hurwitz.
    """
    R = resolvent(A)
    u = np.zeros(A.shape[0]); u[j] += 1; u[i] -= 1
    num = delta * (np.asarray(w) @ R @ u) * (R[i] @ np.asarray(m0, float))
    den = 1.0 - delta * (R[i] @ u)
    if den <= 0:
        return float("nan"), float(den)
    return float(num / den), float(den)


def woodbury_change(A, m0, w, changes):
    """Exact Delta J for simultaneous edge changes [(i, j, delta), ...] (Woodbury).

    -A' = -A - U D V^T with U = [e_j - e_i], V = [e_i], D = diag(delta).
    """
    n = A.shape[0]
    R = resolvent(A)
    r = len(changes)
    U = np.zeros((n, r)); V = np.zeros((n, r)); Dg = np.zeros(r)
    for c, (i, j, de) in enumerate(changes):
        U[j, c] += 1; U[i, c] -= 1; V[i, c] = 1; Dg[c] = de
    Cinv = np.diag(1.0 / Dg)
    core = Cinv - V.T @ R @ U
    w = np.asarray(w, float); m0 = np.asarray(m0, float)
    dJ = (w @ R @ U) @ solve(core, V.T @ R @ m0)
    return float(dJ), float(np.linalg.det(np.eye(r) - np.diag(Dg) @ V.T @ R @ U))


def exact_attribution(A, Ap, m0, w, edges_deltas, removal_deltas=None, scheme="symmetric"):
    """Exact, complete attribution of Delta J = w^T (R' - R) m0 to individual changes.

    Uses R' - R = R (A' - A) R'  (forward) or R' (A' - A) R (reverse); since
    A' - A = sum_e delta_e B_e - diag(delta_d), each scheme splits Delta J into a
    sum of per-change terms that is complete by construction.  "symmetric" is the
    average of forward and reverse.
    """
    n = A.shape[0]
    R = resolvent(A); Rp = resolvent(Ap)
    w = np.asarray(w, float); m0 = np.asarray(m0, float)
    out = {}
    terms = [((i, j), de * edge_operator(n, i, j)) for (i, j, de) in edges_deltas]
    if removal_deltas is not None:
        for i, dd in removal_deltas:
            M = np.zeros((n, n)); M[i, i] = -dd
            terms.append((("d", i), M))
    for key, M in terms:
        fwd = w @ R @ M @ Rp @ m0
        rev = w @ Rp @ M @ R @ m0
        out[key] = {"forward": fwd, "reverse": rev, "symmetric": 0.5 * (fwd + rev)}[scheme]
    return out


def simulate(A, m0, t, q=None):
    """Exact solution m(t) for constant input q via the augmented matrix exponential."""
    n = A.shape[0]
    m0 = np.asarray(m0, float)
    t = np.asarray(t, float)
    if q is None:
        q = np.zeros(n)
    Aa = np.zeros((n + 1, n + 1)); Aa[:n, :n] = A; Aa[:n, n] = q
    x0 = np.r_[m0, 1.0]
    if t.size > 1 and np.allclose(np.diff(t), t[1] - t[0]):
        dt = t[1] - t[0]
        E = expm(Aa * dt); E0 = expm(Aa * t[0])
        X = np.empty((t.size, n + 1)); X[0] = E0 @ x0
        for k in range(1, t.size):
            X[k] = E @ X[k - 1]
        return X[:, :n]
    return np.array([(expm(Aa * tk) @ x0)[:n] for tk in t])


def finite_horizon_resolvent(A, T):
    """int_0^T e^{At} dt = R (I - e^{AT})  (autonomous A, R = (-A)^{-1})."""
    R = resolvent(A)
    return R @ (np.eye(A.shape[0]) - expm(A * T))


def mass_balance_error(A, m0, t, M):
    """|total(t) - total(0) + removed(t)| using the exact removed mass from d."""
    d = -A.sum(axis=0)
    dt = np.diff(t)
    removed = np.r_[0, np.cumsum(0.5 * dt * ((M[1:] @ d) + (M[:-1] @ d)))]
    return np.max(np.abs(M.sum(axis=1) + removed - np.sum(m0)))


def decompose(A):
    """A = B - H with B >= 0 (transfers) and H = diag(h) > 0 (exit rates)."""
    h = -np.diag(A).copy()
    B = A + np.diag(h)
    return B, h


def pure_removal_check(A, U_diag, m0, t):
    """Numerically compare e^{(A-U)t} m0 <= e^{At} m0 elementwise on grid t."""
    Ap = A - np.diag(U_diag)
    M = simulate(A, m0, t); Mp = simulate(Ap, m0, t)
    return float(np.max(Mp - M))
