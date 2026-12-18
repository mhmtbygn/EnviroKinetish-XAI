"""Experiment M4b: targeted search for interaction paradoxes in cooperative nonlinear models
(tenfold transfer changes, saturable-removal and sorption-capacity changes; 250 models, seed 77)."""
import numpy as np, pandas as pd
import exp_m_nonlinear as NL
from envirokinetish import nonlinear as nl


def apply(Mx, ch):
    typ, e, f = ch
    if typ == "K": Mx.K[e] *= f
    elif typ == "V": i, V, Km = Mx.mm[e]; Mx.mm[e] = (i, V * f, Km)
    else: a, b, ka, kd, S = Mx.sorb[e]; Mx.sorb[e] = (a, b, ka, kd, S * f)


def run(n_models=250, seed=77):
    rng = np.random.default_rng(seed); found = []; npairs = 0
    for g in range(n_models):
        M = nl.random_coop(rng, n=int(rng.integers(3, 6)), n_sorb=int(rng.integers(1, 3)), n_mm=int(rng.integers(1, 3)))
        n = M.n; m0 = np.zeros(n); m0[int(rng.integers(n))] = 10 ** rng.uniform(0, 2); m0 = NL._clean_m0(M, m0)
        w = (rng.random(n) < 0.5).astype(float); w[int(rng.integers(n))] = 1.0
        T = min(NL._T(M), 5e4); J0 = nl.risk_nl(M, m0, w, T)[0]
        edges = list(zip(*np.nonzero(M.K)))
        changes = [("K", e, f) for e in edges[:6] for f in (0.1, 10.0)] + [("V", q, 0.2) for q in range(len(M.mm))]
        changes += [c for q in range(len(M.sorb)) for c in (("S", q, 5.0), ("S", q, 0.2))]
        single = []
        for ch in changes:
            Mx = M.copy(); apply(Mx, ch); J = nl.risk_nl(Mx, m0, w, T)[0]
            if J < J0 * (1 - 1e-5): single.append((ch, J))
        for a in range(len(single)):
            for b in range(a + 1, len(single)):
                (c1, J1), (c2, J2) = single[a], single[b]
                if c1[0] == c2[0] and c1[1] == c2[1]: continue
                Mx = M.copy(); apply(Mx, c1); apply(Mx, c2); J12 = nl.risk_nl(Mx, m0, w, T)[0]; npairs += 1
                if J12 > J0 * (1 + 1e-5): found.append(dict(model=g, c1=str(c1), c2=str(c2), J0=J0, J1=J1, J2=J2, J12=J12))
    return pd.DataFrame(found), npairs
