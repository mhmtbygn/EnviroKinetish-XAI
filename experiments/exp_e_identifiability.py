"""Experiment E: hidden reservoirs, observational equivalence and intervention-sign
(non-)identifiability."""
import numpy as np
import pandas as pd

from envirokinetish import identifiability as idf
from envirokinetish import kinetics as kn


def two_compartment_demo(out):
    a0, b0, d10, d20 = 0.3, 0.2, 0.2, 0.1
    u, v, z = a0 + d10, b0 + d20, a0 * b0
    cls = idf.equivalence_class_2c(u, v, z, 401)
    astar = idf.sign_root_2c(u, v, z)
    t = np.linspace(0, 80, 801)
    traj = []
    reps = np.linspace(z / v, u, 5)
    X0 = None
    for a in reps:
        b = z / a; d1 = u - a; d2 = v - b
        A = kn.state_matrix(np.array([[0, a], [b, 0]]), np.array([d1, d2]))
        M = kn.simulate(A, np.array([1.0, 0.0]), t)
        if X0 is None:
            X0 = M[:, 0]
        traj.append({"a": a, "b": b, "d1": d1, "d2": d2, "x": M[:, 0], "y": M[:, 1],
                     "max_dx": float(np.max(np.abs(M[:, 0] - X0)))})
    pd.DataFrame({k: cls[k] for k in ["a", "b", "d1", "d2", "T", "dT_db", "dE_db", "hidden"]}).assign(E=cls["E"]).to_csv(
        f"{out}/exp_e_two_compartment_class.csv", index=False)
    frac_neg = (astar - z / v) / (u - z / v)
    return cls, traj, t, astar, frac_neg, (u, v, z)


def random_classes(rng, n=5000):
    rows = []
    for _ in range(n):
        a, b, d1, d2 = 10 ** rng.uniform(-3, 1, 4)
        u, v, z = a + d1, b + d2, a * b
        astar = idf.sign_root_2c(u, v, z)
        rows.append({"u": u, "v": v, "z": z, "frac_release_reduces_T": (astar - z / v) / (u - z / v),
                     "inside": z / v < astar < u})
    return pd.DataFrame(rows)


def three_chain(rng, out, n_starts=400):
    K0 = np.zeros((3, 3)); K0[0, 1] = 0.3; K0[1, 0] = 0.2; K0[1, 2] = 0.05; K0[2, 1] = 0.01
    d0 = np.array([0.15, 0.02, 0.005])
    edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
    rows = []
    for sensors in ([0], [0, 2]):
        def coeffs(K, d):
            return np.concatenate([idf.tf_coefficients(K, d, 0, o) for o in sensors])
        target = coeffs(K0, d0)

        def build(th):
            K = np.zeros((3, 3)); d = np.zeros(3)
            for k_, (i, j) in enumerate(edges):
                K[i, j] = th[k_]
            d[:] = th[4:]
            return K, d
        from scipy.optimize import least_squares
        th0 = np.r_[[K0[i, j] for i, j in edges], d0]
        sols = []
        for _ in range(n_starts):
            x0 = np.log(th0) + rng.normal(0, 1.2, 7)
            def res(lth):
                K, d = build(np.exp(lth))
                c = coeffs(K, d)
                return (c - target) / np.maximum(np.abs(target), 1e-12)
            r = least_squares(res, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=3000)
            if np.max(np.abs(r.fun)) < 1e-8:
                sols.append(np.exp(r.x))
        for th in sols:
            K, d = build(th)
            A = kn.state_matrix(K, d)
            m0 = np.array([1.0, 0, 0])
            S, E = kn.edge_sensitivity(A, m0, np.ones(3), edges)
            Sx, _ = kn.edge_sensitivity(A, m0, np.array([1.0, 0, 0]), edges)
            z = kn.resolvent(A) @ m0
            rows.append({"sensors": str(sensors), **{f"k{i}{j}": K[i, j] for i, j in edges},
                         **{f"d{i}": d[i] for i in range(3)},
                         "T": z.sum(), "E_obs": z[0], "hidden_burden": z[1:].sum(),
                         **{f"dT_dk{i}{j}": S[q, 0] for q, (i, j) in enumerate(edges)},
                         **{f"dEobs_dk{i}{j}": Sx[q, 0] for q, (i, j) in enumerate(edges)}})
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_e_three_chain_fiber.csv", index=False)
    return df


def run(out, seed=17):
    rng = np.random.default_rng(seed)
    cls, traj, t, astar, frac_neg, uvz = two_compartment_demo(out)
    rc = random_classes(rng)
    rc.to_csv(f"{out}/exp_e_random_classes.csv", index=False)
    tc = three_chain(rng, out)
    summ = {"example_uvz": uvz, "a_star": astar, "frac_class_release_reduces_T": frac_neg,
            "max_output_difference_in_class": max(r["max_dx"] for r in traj),
            "hidden_burden_range": (float(cls["hidden"].min()), float(cls["hidden"].max())),
            "random_classes_with_sign_change": float(rc.inside.mean()),
            "random_frac_min": float(rc.frac_release_reduces_T.min()), "random_frac_max": float(rc.frac_release_reduces_T.max())}
    for s in tc.sensors.unique():
        sub = tc[tc.sensors == s]
        summ[f"chain_{s}_solutions"] = len(sub)
        for col in [c for c in tc.columns if c.startswith("dT_dk")]:
            summ[f"chain_{s}_{col}_sign_range"] = (float(sub[col].min()), float(sub[col].max()))
        for col in [c for c in tc.columns if c.startswith("dEobs_dk")]:
            summ[f"chain_{s}_{col}_sign_range"] = (float(sub[col].min()), float(sub[col].max()))
        summ[f"chain_{s}_param_spread_k12"] = (float(sub.k12.min()), float(sub.k12.max()))
        summ[f"chain_{s}_hidden_range"] = (float(sub.hidden_burden.min()), float(sub.hidden_burden.max()))
    pd.Series(summ).to_csv(f"{out}/exp_e_summary.csv")
    return cls, traj, t, astar, rc, tc, summ
