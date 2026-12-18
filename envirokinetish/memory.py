"""Exact elimination of hidden compartments: physical memory kernels."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve

__all__ = ["partition", "memory_kernel", "integrated_kernel", "memory_time",
           "laplace_check", "memory_index", "kernel_modes"]


def partition(A, obs):
    obs = list(obs)
    hid = [i for i in range(A.shape[0]) if i not in obs]
    return (A[np.ix_(obs, obs)], A[np.ix_(obs, hid)], A[np.ix_(hid, obs)],
            A[np.ix_(hid, hid)], obs, hid)


def memory_kernel(A, obs, t):
    """H(t) = A_xy exp(A_yy t) A_yx  (entrywise >= 0 for Metzler A)."""
    Axx, Axy, Ayx, Ayy, *_ = partition(A, obs)
    return np.array([Axy @ expm(Ayy * tk) @ Ayx for tk in np.atleast_1d(t)])


def integrated_kernel(A, obs):
    """int_0^inf H dt = A_xy (-A_yy)^{-1} A_yx (requires A_yy Hurwitz)."""
    Axx, Axy, Ayx, Ayy, *_ = partition(A, obs)
    return Axy @ solve(-Ayy, Ayx)


def kernel_modes(A, obs):
    """Spectral representation H(t) = sum_k exp(lambda_k t) C_k (diagonalizable A_yy)."""
    Axx, Axy, Ayx, Ayy, *_ = partition(A, obs)
    lam, V = np.linalg.eig(Ayy)
    Vi = np.linalg.inv(V)
    C = [np.real(np.outer(Axy @ V[:, k], Vi[k] @ Ayx)) for k in range(len(lam))]
    return np.real(lam), C


def memory_time(A, obs):
    """Kernel-weighted mean memory time  tau = 1^T A_xy (-A_yy)^{-2} A_yx 1 / 1^T K 1."""
    Axx, Axy, Ayx, Ayy, *_ = partition(A, obs)
    Ri = solve(-Ayy, np.eye(Ayy.shape[0]))
    K1 = Axy @ Ri @ Ayx
    K2 = Axy @ Ri @ Ri @ Ayx
    return float(K2.sum() / K1.sum()) if K1.sum() > 0 else 0.0


def memory_index(A, obs):
    """Graph memory index: fraction of the observed-subsystem cumulative mass that is
    carried by excursions through hidden compartments,
    MI = 1 - 1^T (-A_xx)^{-1} 1 / 1^T (-(A_xx + K))^{-1} 1  in [0, 1)."""
    Axx, Axy, Ayx, Ayy, *_ = partition(A, obs)
    K = integrated_kernel(A, obs)
    no_mem = solve(-Axx, np.ones(Axx.shape[0])).sum()
    with_mem = solve(-(Axx + K), np.ones(Axx.shape[0])).sum()
    return float(1.0 - no_mem / with_mem)


def laplace_check(A, obs, m0, s_values):
    """Exactness of the elimination in the Laplace domain:
    x_hat(s) = (sI - A_xx - H_hat(s))^{-1} (x0 + A_xy (sI - A_yy)^{-1} y0),
    H_hat(s) = A_xy (sI - A_yy)^{-1} A_yx, compared with the full resolvent."""
    Axx, Axy, Ayx, Ayy, obs, hid = partition(A, obs)
    m0 = np.asarray(m0, float); x0, y0 = m0[obs], m0[hid]
    n, nx_, ny = A.shape[0], len(obs), len(hid)
    err = 0.0
    for s in s_values:
        full = solve(s * np.eye(n) - A, m0)[obs]
        Gy = solve(s * np.eye(ny) - Ayy, np.c_[Ayx, y0])
        Hs, gy = Axy @ Gy[:, :nx_], Axy @ Gy[:, nx_]
        red = solve(s * np.eye(nx_) - Axx - Hs, x0 + gy)
        err = max(err, float(np.max(np.abs(red - full)) / max(np.max(np.abs(full)), 1e-300)))
    return err


