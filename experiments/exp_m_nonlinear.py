"""Experiment M: Nonlinear Kinetic Safety Theory on cooperative systems.

M1  adjoint gradients vs central finite differences (random cooperative models)
M2  Kamke removal safety: added first-order or saturable removal never raises
    any compartment at any time (random models x random loads)
M3  load-dependent sign reversal of a single transfer intervention: impossible
    in linear systems (Delta J scales with the load), frequency in nonlinear ones
M4  interaction paradox (two individually beneficial changes, harmful jointly):
    frequency in nonlinear models vs the linear limit (Theorem S10: never)
M5  time-varying risk potential lambda(t) for a sorption example."""
import numpy as np
import pandas as pd

from envirokinetish import kinetics as kn, nonlinear as nl


def _clean_m0(M, m0):
    m0 = np.array(m0, float)
    for (_, b, _, _, _) in M.sorb:
        m0[b] = 0.0
    if m0.sum() == 0:
        free = [i for i in range(M.n) if i not in {s[1] for s in M.sorb}]
        m0[free[0]] = 1.0
    return m0


def _T(model):
    A = kn.state_matrix(model.K, model.d)
    return 60.0 / max(-kn.spectral_abscissa(A), 1e-4)


def m1_adjoint(n_models=30, seed=1):
    rng = np.random.default_rng(seed); rows = []
    for g in range(n_models):
        M = nl.random_coop(rng, n=int(rng.integers(3, 6)))
        n = M.n; m0 = np.zeros(n); m0[0] = rng.uniform(0.5, 5); m0 = _clean_m0(M, m0); w = rng.random(n)
        T = min(_T(M), 5e4)
        J, ge, gd, lam0 = nl.adjoint_gradient(M, m0, w, T)
        (i, j), g_ad = list(ge.items())[int(rng.integers(len(ge)))]
        h = 1e-4 * M.K[i, j]
        Mp = M.copy(); Mp.K[i, j] += h; Mm = M.copy(); Mm.K[i, j] -= h
        fd = (nl.risk_nl(Mp, m0, w, T)[0] - nl.risk_nl(Mm, m0, w, T)[0]) / (2 * h)
        k = int(rng.integers(n)); hd = 1e-4 * max(M.d[k], 1e-3)
        Mp = M.copy(); Mp.d[k] += hd; Mm = M.copy(); Mm.d[k] = max(Mm.d[k] - hd, 0)
        fdd = (nl.risk_nl(Mp, m0, w, T)[0] - nl.risk_nl(Mm, m0, w, T)[0]) / (Mp.d[k] - Mm.d[k])
        rows.append(dict(model=g, n=n, J=J, rel_err_edge=abs(fd - g_ad) / max(abs(fd), 1e-12 * J),
                         rel_err_removal=abs(fdd - gd[k]) / max(abs(fdd), 1e-12 * J), removal_grad_nonpos=gd[k] <= 1e-12 * J))
    return pd.DataFrame(rows)


def m2_kamke(n_models=200, seed=2):
    rng = np.random.default_rng(seed); rows = []
    for g in range(n_models):
        M = nl.random_coop(rng, n=int(rng.integers(3, 7)), n_sorb=int(rng.integers(0, 3)), n_mm=int(rng.integers(0, 3)))
        n = M.n; m0 = rng.random(n) * rng.uniform(0.1, 10) * (rng.random(n) < 0.6); m0[0] += 1; m0 = _clean_m0(M, m0)
        T = min(_T(M), 5e4)
        M2 = M.copy()
        k = int(rng.integers(n))
        if rng.random() < 0.5 or not M.mm:
            M2.d[k] += 10 ** rng.uniform(-3, -0.5); kind = "first-order"
        else:
            q = int(rng.integers(len(M2.mm))); i, V, Km = M2.mm[q]; M2.mm[q] = (i, V * 2.0, Km); kind = "saturable"
        s1 = nl.simulate_nl(M, m0, T); s2 = nl.simulate_nl(M2, m0, T)
        y2 = s2.sol(s1.t)[:n]
        viol = float(np.max(y2 - s1.y[:n]) / max(s1.y[:n].max(), 1e-300))
        rows.append(dict(model=g, kind=kind, max_rel_violation=viol, safe=viol <= 1e-6))
    return pd.DataFrame(rows)


def m3_load_reversal(n_models=300, loads=(0.01, 0.1, 1, 10, 100), seed=3):
    rng = np.random.default_rng(seed); rows = []
    for g in range(n_models):
        M = nl.random_coop(rng, n=int(rng.integers(3, 6)), n_sorb=int(rng.integers(1, 3)), n_mm=int(rng.integers(0, 2)))
        n = M.n; src = int(rng.integers(n)); base = _clean_m0(M, np.eye(n)[src])
        rec = int(rng.integers(n)); W = np.c_[np.ones(n), np.eye(n)[rec]]
        edges = list(zip(*np.nonzero(M.K)))
        i, j = edges[int(rng.integers(len(edges)))]
        M2 = M.copy(); M2.K[i, j] *= 2.0
        T = min(max(_T(M), _T(M2)), 5e4)
        signs = []
        for L in loads:
            J1 = nl.risk_nl(M, L * base, W[:, 0], T)[1]; J2 = nl.risk_nl(M2, L * base, W[:, 0], T)[1]
            dJ = W.T @ (J2 - J1); Jb = W.T @ J1
            signs.append(np.where(np.abs(dJ) < 1e-9 * np.maximum(Jb, 1e-300), 0, np.sign(dJ)))
        S = np.array(signs)
        rev = [bool(np.any(S[:, l] > 0) and np.any(S[:, l] < 0)) for l in range(2)]
        rows.append(dict(model=g, edge=f"{i}->{j}", reversal_total=rev[0], reversal_receptor=rev[1],
                         signs_total="".join("+0-"[1 - int(s)] for s in S[:, 0]),
                         signs_receptor="".join("+0-"[1 - int(s)] for s in S[:, 1])))
    return pd.DataFrame(rows)


def m4_interaction(n_models=300, seed=4, linear=False):
    rng = np.random.default_rng(seed); rows = []
    for g in range(n_models):
        M = nl.random_coop(rng, n=int(rng.integers(3, 6)), n_sorb=0 if linear else int(rng.integers(1, 3)),
                           n_mm=0 if linear else int(rng.integers(0, 2)))
        n = M.n; m0 = np.zeros(n); m0[int(rng.integers(n))] = 10 ** rng.uniform(-1, 1.5); m0 = _clean_m0(M, m0)
        w = (rng.random(n) < 0.5).astype(float); w[int(rng.integers(n))] = 1.0
        edges = list(zip(*np.nonzero(M.K)))
        if len(edges) < 2:
            continue
        T = min(_T(M), 5e4)
        J0 = nl.risk_nl(M, m0, w, T)[0]
        pairs = 0; paradox = 0
        idx = rng.permutation(len(edges))[:6]
        cands = []
        for q in idx:
            for f in (0.25, 3.0):
                Mx = M.copy(); e = edges[q]; Mx.K[e] *= f
                Jx = nl.risk_nl(Mx, m0, w, T)[0]
                if Jx < J0 * (1 - 1e-6):
                    cands.append((e, f, Jx))
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                (e1, f1, J1), (e2, f2, J2) = cands[a], cands[b]
                if e1 == e2:
                    continue
                Mx = M.copy(); Mx.K[e1] *= f1; Mx.K[e2] *= f2
                J12 = nl.risk_nl(Mx, m0, w, T)[0]
                pairs += 1
                paradox += int(J12 > J0 * (1 + 1e-6))
        rows.append(dict(model=g, linear=linear, beneficial_pairs=pairs, interaction_paradox=paradox))
    return pd.DataFrame(rows)


def m5_example():
    """Two-compartment dissolved/sorbed system with Langmuir sorption and a
    downstream receptor; returns lambda(t) on a grid for two loads."""
    K = np.zeros((3, 3)); K[0, 2] = 0.05            # dissolved -> receptor
    d = np.array([0.02, 0.0005, 0.1])
    M = nl.CoopModel(K, d, sorb=[(0, 1, 0.5, 0.01, 1.0)])
    out = {}
    for load in (0.1, 10.0):
        m0 = np.r_[load, 0, 0]; T = 4000.0
        J, ge, gd, lam0 = nl.adjoint_gradient(M, m0, np.r_[0, 0, 1.0], T)
        out[load] = dict(J=J, grad_edges={f"{i}->{j}": v for (i, j), v in ge.items()}, grad_d=gd.tolist(), lambda0=lam0.tolist())
    return out


def m3_replay(target, loads, seed=3):
    """Regenerate model `target` of m3_load_reversal (same random stream) and
    return Delta J / J of the doubled transfer for each load and metric."""
    rng = np.random.default_rng(seed)
    for g in range(target + 1):
        M = nl.random_coop(rng, n=int(rng.integers(3, 6)), n_sorb=int(rng.integers(1, 3)), n_mm=int(rng.integers(0, 2)))
        n = M.n; src = int(rng.integers(n)); base = _clean_m0(M, np.eye(n)[src])
        rec = int(rng.integers(n)); W = np.c_[np.ones(n), np.eye(n)[rec]]
        edges = list(zip(*np.nonzero(M.K)))
        i, j = edges[int(rng.integers(len(edges)))]
    M2 = M.copy(); M2.K[i, j] *= 2.0
    T = min(max(_T(M), _T(M2)), 5e4)
    out = []
    for L in loads:
        z1 = nl.risk_nl(M, L * base, W[:, 0], T)[1]; z2 = nl.risk_nl(M2, L * base, W[:, 0], T)[1]
        out.append((W.T @ (z2 - z1)) / (W.T @ z1))
    return np.array(out), (i, j), M
