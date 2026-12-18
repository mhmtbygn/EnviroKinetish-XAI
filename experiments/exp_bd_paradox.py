"""Experiments B and D: random environmental graphs and paradox frequencies under
explicitly stated simulation distributions (not real-world frequencies)."""
import numpy as np
import pandas as pd

from envirokinetish import kinetics as kn
from envirokinetish import paradox


def _peaks(A, m0, t):
    return kn.simulate(A, m0, t).max(axis=0)


def one_graph(rng, g):
    n = int(rng.integers(2, 11))
    dens = rng.uniform(0.15, 0.8)
    regime = rng.choice(["fast", "mixed", "slow"])
    rs = {"fast": (-1, 1), "mixed": (-2.5, 0.5), "slow": (-3, -1)}[regime]
    K, d, A = paradox.random_model(rng, n, dens, rate_scale=rs, removal_frac=rng.uniform(0.2, 0.9),
                                    reciprocity=rng.uniform(0, 0.8))
    src = int(rng.integers(n)); m0 = np.zeros(n); m0[src] = 1.0
    rec = int(rng.integers(n))
    W = np.c_[np.ones(n), np.eye(n)[rec], rng.uniform(0, 1, n)]   # persistence, receptor exposure, toxicity
    R = kn.resolvent(A); z = R @ m0; J = W.T @ z
    lam = -kn.spectral_abscissa(A)
    t = np.linspace(0, 12 / lam, 240)
    pk = _peaks(A, m0, t)
    E = kn.edge_list(K)
    rec_rows = []
    # (i) edge strengthening x2 for every edge (exact via Sherman-Morrison denominators)
    for (i, j) in E:
        K2 = K.copy(); K2[i, j] *= 2
        A2 = kn.state_matrix(K2, d)
        z2 = kn.resolvent(A2) @ m0; J2 = W.T @ z2
        dT = z2.sum() - z.sum()
        P1 = dT < -1e-12 * z.sum() and np.any(z2 > z * (1 + 1e-9) + 1e-15)
        dJ = J2 - J
        P3 = np.any(dJ < -1e-9 * np.abs(J)) and np.any(dJ > 1e-9 * np.abs(J))
        pk2 = _peaks(A2, m0, t)
        P4 = dT < -1e-12 * z.sum() and np.any(pk2 > pk * (1 + 1e-6) + 1e-12)
        rec_rows.append(("edge", P1, P3, P4))
    # (ii) pure removal at a random node (theory: never paradoxical for nonnegative weights)
    v = int(rng.integers(n)); d2 = d.copy(); d2[v] += 0.5 * (d.max() + 1e-3)
    A3 = kn.state_matrix(K, d2); z3 = kn.resolvent(A3) @ m0; J3 = W.T @ z3
    pk3 = _peaks(A3, m0, t)
    rec_rows.append(("removal", bool(np.any(z3 > z * (1 + 1e-9) + 1e-15)),
                     bool(np.any(J3 - J > 1e-9 * np.abs(J))), bool(np.any(pk3 > pk * (1 + 1e-6) + 1e-12))))
    # (iii) redirection: halve i->j and add the same rate to i->k
    if len(E) >= 1 and n >= 3:
        i, j = E[int(rng.integers(len(E)))]
        k = int(rng.choice([x for x in range(n) if x not in (i, j)]))
        K4 = K.copy(); dk = 0.5 * K4[i, j]; K4[i, j] -= dk; K4[i, k] += dk
        A4 = kn.state_matrix(K4, d); z4 = kn.resolvent(A4) @ m0; J4 = W.T @ z4
        dT = z4.sum() - z.sum(); dJ = J4 - J
        rec_rows.append(("redirect", bool(dT < -1e-12 * z.sum() and np.any(z4 > z * (1 + 1e-9) + 1e-15)),
                         bool(np.any(dJ < -1e-9 * np.abs(J)) and np.any(dJ > 1e-9 * np.abs(J))),
                         bool(dT < 0 and np.any(_peaks(A4, m0, t) > pk * (1 + 1e-6) + 1e-12))))
    # P2 resurrection (baseline trajectory, threshold 0.5 x node peak)
    M = kn.simulate(A, m0, t)
    P2 = any(paradox.resurrection(M[:, q], 0.5 * M[:, q].max()) for q in range(n) if M[:, q].max() > 0)
    P2_src = paradox.resurrection(M[:, src], 0.5 * M[:, src].max())
    real_spec = bool(np.max(np.abs(np.linalg.eigvals(A).imag)) < 1e-10)
    # P6 interaction on persistence for up to 15 random edge pairs (x2 each)
    P6 = False; psi_neg = 0; npair = 0
    if len(E) >= 2:
        for _ in range(min(15, len(E) * (len(E) - 1) // 2)):
            a, b = rng.choice(len(E), 2, replace=False)
            e, f = E[a], E[b]

            def Jfun(x, y):
                K5 = K.copy(); K5[e] *= (1 + x); K5[f] *= (1 + y)
                return float(np.ones(n) @ kn.resolvent(kn.state_matrix(K5, d)) @ m0)
            flag, psi = paradox.interaction_paradox(Jfun, 1.0, 1.0)
            P6 |= flag; npair += 1; psi_neg += psi < 0
    out = []
    for kind, p1, p3, p4 in rec_rows:
        out.append({"graph": g, "n": n, "density": dens, "regime": regime, "edges": len(E),
                    "kind": kind, "P1": p1, "P3": p3, "P4": p4})
    gl = {"graph": g, "n": n, "density": dens, "regime": regime, "edges": len(E), "P2": P2, "P2_source": P2_src,
          "real_spectrum": real_spec, "P6": P6, "pairs": npair, "psi_neg": psi_neg,
          "has_cycle": bool(np.any(np.diag(np.linalg.matrix_power((K > 0).astype(float) + 0, n) @ np.ones((n, n))) > 0))}
    return out, gl


def run(out, n_graphs=10000, seed=7):
    rng = np.random.default_rng(seed)
    inter, glob = [], []
    for g in range(n_graphs):
        o, gl = one_graph(rng, g)
        inter += o; glob.append(gl)
    di = pd.DataFrame(inter); dg = pd.DataFrame(glob)
    di.to_csv(f"{out}/exp_d_interventions.csv", index=False)
    dg.to_csv(f"{out}/exp_d_graphs.csv", index=False)
    freq = di.groupby("kind")[["P1", "P3", "P4"]].mean()
    freq["count"] = di.groupby("kind").size()
    freq.to_csv(f"{out}/exp_d_frequencies.csv")
    by_n = di[di.kind == "edge"].groupby("n")[["P1", "P3", "P4"]].mean()
    by_n = by_n.join(dg.groupby("n")[["P2", "P2_source", "P6"]].mean())
    by_n.to_csv(f"{out}/exp_d_by_n.csv")
    minimal = {p: int(di[di[p]].n.min()) if di[p].any() else None for p in ["P1", "P3", "P4"]}
    for p in ["P2", "P2_source", "P6"]:
        minimal[p] = int(dg[dg[p]].n.min()) if dg[p].any() else None
    rs = dg[dg.real_spectrum]
    minimal["P2_source_real_spectrum"] = int(rs[rs.P2_source].n.min()) if rs.P2_source.any() else None
    minimal["P2_any_real_spectrum"] = int(rs[rs.P2].n.min()) if rs.P2.any() else None
    pd.Series(minimal).to_csv(f"{out}/exp_d_minimal_n.csv")
    return di, dg, freq, by_n, minimal
