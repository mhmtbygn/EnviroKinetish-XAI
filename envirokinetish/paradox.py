"""Paradox definitions (P1-P6), random physically valid graphs and the
two-compartment closed forms."""
from __future__ import annotations

import numpy as np

from .kinetics import resolvent, simulate, state_matrix

__all__ = ["random_model", "two_compartment", "detect_paradoxes", "resurrection",
           "interaction_paradox"]


def random_model(rng, n, density, rate_scale=(-2, 0.5), removal_scale=(-3, -0.5),
                 removal_frac=0.5, reciprocity=0.3):
    """Random weighted digraph with log-uniform rates.  Guaranteed Hurwitz by
    requiring at least one removing compartment reachable from every node."""
    while True:
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j and rng.random() < density:
                    K[i, j] = 10 ** rng.uniform(*rate_scale)
        for i in range(n):
            for j in range(i + 1, n):
                if K[i, j] > 0 and K[j, i] == 0 and rng.random() < reciprocity:
                    K[j, i] = 10 ** rng.uniform(*rate_scale)
        U = (K > 0) | (K > 0).T
        seen = {0}; st = [0]
        while st:
            u = st.pop()
            for v in np.nonzero(U[u])[0]:
                if v not in seen:
                    seen.add(int(v)); st.append(int(v))
        if len(seen) < n:  # require a weakly connected environmental graph
            continue
        d = np.where(rng.random(n) < removal_frac, 10 ** rng.uniform(*removal_scale, n), 0.0)
        if d.sum() == 0:
            d[rng.integers(n)] = 10 ** rng.uniform(*removal_scale)
        A = state_matrix(K, d)
        if np.max(np.linalg.eigvals(A).real) < -1e-9:
            return K, d, A


def two_compartment(a, b, d1, d2):
    """x' = -(a+d1) x + b y,  y' = a x - (b+d2) y;  x(0)=0, y(0)=1.
    Returns Delta, E = int x, T = int (x+y), dE/db, dT/db."""
    D = (a + d1) * d2 + b * d1
    E = b / D
    T = (a + d1 + b) / D
    dE = (a + d1) * d2 / D ** 2
    dT = (a + d1) * (d2 - d1) / D ** 2
    return D, E, T, dE, dT


def resurrection(x, tau):
    """True iff the series drops below tau after having exceeded it and later
    exceeds tau again (threshold rebound)."""
    above = x >= tau
    k = np.argmax(above) if above.any() else None
    if k is None:
        return False
    after = above[k:]
    drops = np.nonzero(~after)[0]
    if drops.size == 0:
        return False
    return bool(after[drops[0]:].any())


def detect_paradoxes(A, Ap, m0, W, t, peak_nodes=None, tau_frac=0.5, obs=None):
    """Evaluate P1-P4 for an intervention A -> Ap (P5, P6 need model pairs)."""
    R = resolvent(A); Rp = resolvent(Ap)
    z = R @ m0; zp = Rp @ m0
    T, Tp = z.sum(), zp.sum()
    J = W.T @ z; Jp = W.T @ zp
    flags = {}
    flags["P1"] = bool(Tp < T * (1 - 1e-10) and np.any(zp > z * (1 + 1e-10) + 1e-14))
    dJ = Jp - J
    flags["P3"] = bool(np.any(dJ < -1e-12 * np.abs(J)) and np.any(dJ > 1e-12 * np.abs(J)))
    M = simulate(A, m0, t); Mp = simulate(Ap, m0, t)
    nodes = range(A.shape[0]) if peak_nodes is None else peak_nodes
    flags["P4"] = bool(Tp < T * (1 - 1e-10) and any(Mp[:, k].max() > M[:, k].max() * (1 + 1e-9) for k in nodes))
    obs = list(range(A.shape[0])) if obs is None else obs
    res = []
    for k in obs:
        pk = Mp[:, k].max()
        if pk > 0:
            res.append(resurrection(Mp[:, k], tau_frac * pk) and not resurrection(M[:, k], tau_frac * M[:, k].max()))
    flags["P2"] = bool(any(res))
    return flags, {"T": T, "Tp": Tp, "J": J, "Jp": Jp}


def interaction_paradox(Jfun, de, df):
    """P6: each single change beneficial (J decreases) but joint change adverse."""
    J0 = Jfun(0, 0); Je = Jfun(de, 0); Jf = Jfun(0, df); Jef = Jfun(de, df)
    psi = Jef - Je - Jf + J0
    return bool(Je < J0 and Jf < J0 and Jef > J0), psi
