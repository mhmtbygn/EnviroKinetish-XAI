"""Intervention-sign identifiability."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .kinetics import resolvent, state_matrix

__all__ = ["equivalence_class_2c", "sign_root_2c", "tf_coefficients", "fiber_samples"]


def equivalence_class_2c(u, v, z, num=201):
    """All physically feasible (a, b, d1, d2) with a+d1=u, b+d2=v, ab=z.
    Parameterized by a in [z/v, u]."""
    a = np.linspace(z / v, u, num)
    b = z / a
    d1 = u - a
    d2 = v - b
    det = u * v - z
    T_x = (v + a) / det      # total persistence, unit pulse into x
    E_x = v / det            # observed persistence (identifiable)
    dT_db = a * (d2 - d1) / det ** 2
    dE_db = a * d2 / det ** 2
    hidden = a / det
    return dict(a=a, b=b, d1=d1, d2=d2, T=T_x, E=E_x, dT_db=dT_db, dE_db=dE_db, hidden=hidden)


def sign_root_2c(u, v, z):
    """Root a* of d2 - d1 = a - z/a + v - u inside (z/v, u): the sign switch."""
    p = v - u
    return (-p + np.sqrt(p * p + 4 * z)) / 2


def tf_coefficients(K, d, inp, out):
    """Markov-parameter based input-output invariants: denominator char. poly
    coefficients and numerator coefficients of G(s) = c^T (sI-A)^{-1} b."""
    A = state_matrix(K, d)
    n = A.shape[0]
    b = np.zeros(n); b[inp] = 1
    c = np.zeros(n); c[out] = 1
    den = np.poly(A)[1:]
    # numerator via Markov parameters h_k = c^T A^k b and Newton identities
    h = [c @ np.linalg.matrix_power(A, k) @ b for k in range(n)]
    a = np.r_[1.0, den]
    num = [sum(a[j] * h[k - j] for j in range(k + 1)) for k in range(n)]
    return np.r_[den, num]


def fiber_samples(K0, d0, edges, removal_nodes, inp, out, n_starts, rng, tol=1e-9):
    """Sample parameter vectors with identical input-output invariants (the fiber)."""
    target = tf_coefficients(K0, d0, inp, out)
    n = K0.shape[0]
    theta0 = np.r_[[K0[i, j] for i, j in edges], [d0[i] for i in removal_nodes]]

    def build(th):
        K = np.zeros((n, n)); d = np.zeros(n)
        for k, (i, j) in enumerate(edges):
            K[i, j] = th[k]
        for k, i in enumerate(removal_nodes):
            d[i] = th[len(edges) + k]
        return K, d

    def res(lth):
        K, d = build(np.exp(lth))
        return (tf_coefficients(K, d, inp, out) - target) / np.abs(target)

    sols = []
    for _ in range(n_starts):
        x0 = np.log(theta0) + rng.normal(0, 1.0, theta0.size)
        r = least_squares(res, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
        if np.max(np.abs(r.fun)) < tol:
            sols.append(build(np.exp(r.x)))
    return sols, build, target
