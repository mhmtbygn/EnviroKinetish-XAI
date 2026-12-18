"""Nonlinear Kinetic Safety Theory: cooperative (state-dependent Metzler) systems.

Model:  m' = f(m; theta) = A_lin m + sum_s F_s(m) - sum_i V_i m_i/(K_i + m_i)
  * A_lin: linear transfers and first-order removal (Metzler, columns sum to -d)
  * Langmuir sorption links s = (w -> b): flux = ka m_w (1 - m_b/S) - kd m_b,
    moving mass from the dissolved compartment w to the sorbed compartment b
  * Michaelis-Menten removal at compartment i.

On the invariant set {0 <= m_b <= S}, the Jacobian is Metzler (the system is
cooperative), which gives:
  - Kamke comparison: if f' <= f pointwise (pure added removal, linear or
    saturable), then m'(t) <= m(t) for all t: nonlinear pure-removal safety.
  - Time-varying risk potential lambda(t): adjoint of the linearisation along
    the trajectory, lambda' = -Df(m(t))^T lambda - w, lambda(T) = 0.  For a
    linear transfer i->j,  dJ/dk_ij = int (lambda_j - lambda_i) m_i dt.
    In the linear autonomous case lambda(t) -> P = (-A^T)^{-1} w (constant).
  - Unlike the linear case, the sign of an intervention may depend on the load
    (scaling of m0) and two individually beneficial changes may combine into a
    harmful one (interaction paradox, impossible for linear integrated risks).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .kinetics import state_matrix

__all__ = ["CoopModel", "simulate_nl", "risk_nl", "adjoint_gradient", "random_coop"]


@dataclass
class CoopModel:
    K: np.ndarray                      # linear transfer rates K[i,j]: i -> j
    d: np.ndarray                      # first-order removal
    sorb: list = field(default_factory=list)   # (w, b, ka, kd, S)
    mm: list = field(default_factory=list)     # (i, V, Km)

    def copy(self):
        return CoopModel(self.K.copy(), self.d.copy(), [tuple(s) for s in self.sorb], [tuple(m) for m in self.mm])

    @property
    def n(self):
        return self.K.shape[0]

    def _A(self):
        key = (self.K.tobytes(), self.d.tobytes())
        if getattr(self, "_akey", None) != key:
            self._acache = state_matrix(self.K, self.d); self._akey = key
        return self._acache

    def rhs(self, m):
        f = self._A() @ m
        for (w, b, ka, kd, S) in self.sorb:
            fl = ka * m[w] * max(1.0 - m[b] / S, 0.0) - kd * m[b]
            f[w] -= fl; f[b] += fl
        for (i, V, Km) in self.mm:
            f[i] -= V * max(m[i], 0.0) / (Km + max(m[i], 0.0))
        return f

    def jac(self, m):
        Jm = self._A().copy()
        for (w, b, ka, kd, S) in self.sorb:
            sat = max(1.0 - m[b] / S, 0.0)
            dfl_dw = ka * sat
            dfl_db = -ka * m[w] / S - kd
            Jm[w, w] -= dfl_dw; Jm[b, w] += dfl_dw
            Jm[w, b] -= dfl_db; Jm[b, b] += dfl_db
        for (i, V, Km) in self.mm:
            mi = max(m[i], 0.0)
            Jm[i, i] -= V * Km / (Km + mi) ** 2
        return Jm


def simulate_nl(model, m0, T, n_eval=400, rtol=1e-9, atol=1e-13, method="LSODA"):
    n = model.n
    model._akey = None
    def fun(t, y):
        m = y[:n]
        return np.r_[model.rhs(m), m]   # augmented cumulative mass
    def jac(t, y):
        Jm = model.jac(y[:n]); Z = np.zeros((2 * n, 2 * n))
        Z[:n, :n] = Jm; Z[n:, :n] = np.eye(n)
        return Z
    teval = np.r_[0, np.geomspace(1e-3 * T, T, n_eval - 1)]
    sol = solve_ivp(fun, (0, T), np.r_[m0, np.zeros(n)], method=method, jac=jac, rtol=rtol,
                    atol=atol, t_eval=teval, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def risk_nl(model, m0, w, T, rtol=1e-9, method="LSODA"):
    sol = simulate_nl(model, m0, T, rtol=rtol, method=method)
    n = model.n
    z = sol.y[n:, -1]
    return float(np.asarray(w) @ z), z, sol


def adjoint_gradient(model, m0, w, T, edges=None):
    """Adjoint gradient of J = int_0^T w^T m dt with respect to every linear
    transfer k_ij in `edges` and every first-order removal d_i.  Returns
    (J, grad_edges dict, grad_d array, lambda(0))."""
    n = model.n; w = np.asarray(w, float)
    sol = simulate_nl(model, m0, T, n_eval=600)
    edges = edges if edges is not None else list(zip(*np.nonzero(model.K)))
    ne = len(edges)

    def fun(s, y):            # reverse time s = T - t
        t = T - s
        m = sol.sol(t)[:n]
        lam = y[:n]
        dlam = model.jac(m).T @ lam + w           # d lambda / ds
        ge = np.array([(lam[j] - lam[i]) * m[i] for (i, j) in edges])
        gd = -lam * m
        return np.r_[dlam, ge, gd]
    y0 = np.zeros(n + ne + n)
    back = solve_ivp(fun, (0, T), y0, method="LSODA", rtol=1e-9, atol=1e-14)
    yT = back.y[:, -1]
    lam0 = yT[:n]
    return float(w @ sol.y[n:, -1]), dict(zip(edges, yT[n:n + ne])), yT[n + ne:], lam0


def random_coop(rng, n=5, dens=0.45, n_sorb=1, n_mm=1, removal_frac=0.5):
    """Random cooperative model: log-uniform linear rates, Langmuir links and MM sinks."""
    while True:
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j and rng.random() < dens:
                    K[i, j] = 10 ** rng.uniform(-2, 0.5)
        d = np.where(rng.random(n) < removal_frac, 10 ** rng.uniform(-2.5, -0.5, n), 0.0)
        if d.sum() == 0:
            d[rng.integers(n)] = 10 ** rng.uniform(-2, -0.5)
        A = state_matrix(K, d)
        if np.max(np.linalg.eigvals(A).real) < -1e-6:
            break
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    rng.shuffle(pairs)
    sorb = []
    used_b = set()
    for (a, b) in pairs:
        if len(sorb) >= n_sorb:
            break
        if b in used_b or a in used_b:
            continue
        sorb.append((a, b, 10 ** rng.uniform(-1, 0.5), 10 ** rng.uniform(-2, -0.5), 10 ** rng.uniform(-1, 0.5)))
        used_b.add(b)
    # a sorbed compartment receives mass only through its Langmuir link, so that
    # 0 <= m_b <= S is invariant and the Jacobian stays Metzler (cooperative)
    for (_, b, _, _, _) in sorb:
        K[:, b] = 0.0
    if np.count_nonzero(K) < 2:
        return random_coop(rng, n, dens, n_sorb, n_mm, removal_frac)
    A = state_matrix(K, d)
    if np.max(np.linalg.eigvals(A).real) >= -1e-9:
        d = d + 1e-3
    mm = [(int(i), 10 ** rng.uniform(-1.5, 0), 10 ** rng.uniform(-1, 0.5)) for i in rng.choice(n, n_mm, replace=False)]
    return CoopModel(K, d, sorb, mm)
