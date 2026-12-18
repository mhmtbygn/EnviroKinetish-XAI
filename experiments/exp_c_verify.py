"""Experiment C: exact mathematical verification against independent computations."""
import time

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import solve_ivp

from envirokinetish import decomposition as dc
from envirokinetish import kinetics as kn
from envirokinetish import memory, paradox


def symbolic_two_compartment():
    a, b, d1, d2 = sp.symbols("a b d1 d2", positive=True)
    A = sp.Matrix([[-(a + d1), b], [a, -(b + d2)]])
    z = (-A).inv() * sp.Matrix([0, 1])
    D = (a + d1) * d2 + b * d1
    E, T = sp.simplify(z[0]), sp.simplify(z[0] + z[1])
    checks = {
        "E == b/Delta": sp.simplify(E - b / D) == 0,
        "T == (a+d1+b)/Delta": sp.simplify(T - (a + d1 + b) / D) == 0,
        "dE/db": sp.simplify(sp.diff(E, b) - (a + d1) * d2 / D ** 2) == 0,
        "dT/db": sp.simplify(sp.diff(T, b) - (a + d1) * (d2 - d1) / D ** 2) == 0,
        # extension: arbitrary initial condition (x0, y0)
    }
    x0, y0 = sp.symbols("x0 y0", nonnegative=True)
    z2 = (-A).inv() * sp.Matrix([x0, y0])
    T2 = sp.simplify(z2[0] + z2[1])
    dT2 = sp.factor(sp.simplify(sp.diff(T2, b)))
    # unequal volumes: concentration-weighted exposure w = (1/V1, 1/V2)
    V1, V2 = sp.symbols("V1 V2", positive=True)
    Jc = sp.simplify(z2[0] / V1 + z2[1] / V2)
    dJc = sp.factor(sp.simplify(sp.diff(Jc, b)))
    # finite horizon: int_0^tau with tau symbolic is checked numerically below
    return checks, str(dT2), str(dJc)


def run(out, n_graphs=2000, seed=20261213):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for g in range(n_graphs):
        n = int(rng.integers(3, 9))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.2, 0.7))
        m0 = rng.dirichlet(np.ones(n)); w = rng.uniform(0, 1, n)
        R = kn.resolvent(A)
        J = float(w @ R @ m0)
        # ODE cumulative mass vs resolvent
        Tend = 40.0 / min(1e-3, -kn.spectral_abscissa(A)) if False else None
        lam = -kn.spectral_abscissa(A)
        Th = 30.0 / lam
        sol = solve_ivp(lambda t, y: np.r_[A @ y[:n], w @ y[:n]], (0, Th), np.r_[m0, 0.0],
                        method="LSODA", rtol=1e-10, atol=1e-13)
        J_ode = sol.y[-1, -1]
        J_fin = float(w @ kn.finite_horizon_resolvent(A, Th) @ m0)
        # edge sensitivities vs complex-step-free central differences
        E = kn.edge_list(K)
        i, j = E[rng.integers(len(E))]
        S, _ = kn.edge_sensitivity(A, m0, w, [(i, j)])
        h = 1e-6 * max(K[i, j], 1e-3)
        Kp = K.copy(); Kp[i, j] += h; Km = K.copy(); Km[i, j] -= h
        fd = (kn.risk(kn.state_matrix(Kp, d), m0, w) - kn.risk(kn.state_matrix(Km, d), m0, w)) / (2 * h)
        # Sherman-Morrison with random feasible delta (including deletion)
        de = rng.choice([-K[i, j], -0.5 * K[i, j], 0.5 * K[i, j], 5 * K[i, j]])
        K2 = K.copy(); K2[i, j] += de
        A2 = kn.state_matrix(K2, d)
        stable2 = kn.is_stable(A2)
        sm, den = kn.finite_edge_change(A, m0, w, i, j, de)
        direct = kn.risk(A2, m0, w) - J if stable2 else np.nan
        detratio = np.linalg.det(-A2) / np.linalg.det(-A)
        # Woodbury with 3 random changes
        ch = [(a, b, 0.3 * K[a, b]) for a, b in [E[k] for k in rng.choice(len(E), min(3, len(E)), replace=False)]]
        K3 = K.copy()
        for a, b, x in ch:
            K3[a, b] += x
        wb, _ = kn.woodbury_change(A, m0, w, ch)
        dir3 = kn.risk(kn.state_matrix(K3, d), m0, w) - J
        # removal sensitivity sign and pure-removal ordering
        rs = kn.removal_sensitivity(A, m0, w[:, None])
        tgrid = np.linspace(0, Th, 60)
        pr = kn.pure_removal_check(A, rng.uniform(0, 0.2, n), m0, tgrid)
        # motif decomposition completeness (n <= 7)
        if n <= 7:
            D = dc.motif_decomposition(A, m0, w)
            comp = abs(D["residual"]) / J
            neg = min([0.0] + list(D["motif"].values()))
            nst = D["n_states"]
        else:
            comp, neg, nst = np.nan, np.nan, np.nan
        bnd, ex, gam = dc.tail_bound(A, m0, w, 20)
        rows.append({
            "graph": g, "n": n, "edges": len(E), "rel_err_ode": abs(J_ode - J) / J,
            "rel_err_finite_horizon": abs(J_fin - J_ode) / J,
            "rel_err_grad_fd": abs(S[0, 0] - fd) / max(abs(fd), 1e-12 * J),
            "delta_over_k": de / K[i, j], "stable_after": stable2,
            "sm_den": den, "det_ratio": detratio, "rel_err_sm": abs(sm - direct) / J if stable2 else np.nan,
            "den_vs_det": abs(den - detratio), "rel_err_woodbury": abs(wb - dir3) / J,
            "removal_sens_max": float(rs.max()), "pure_removal_violation": pr,
            "decomp_rel_residual": comp, "decomp_min_part": neg, "decomp_states": nst,
            "tail_bound_K20": bnd, "tail_exact_K20": ex, "gamma": gam,
        })
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_c_verification.csv", index=False)
    checks, dT2, dJc = symbolic_two_compartment()
    # memory kernel exactness on 50 graphs
    mem = []
    for g in range(50):
        n = int(rng.integers(3, 7))
        K, d, A = paradox.random_model(rng, n, 0.5)
        obs = sorted(rng.choice(n, int(rng.integers(1, n)), replace=False).tolist())
        lam = -kn.spectral_abscissa(A)
        t = np.linspace(0, 5 / lam, 600)
        mm0 = rng.dirichlet(np.ones(n))
        lap = memory.laplace_check(A, obs, mm0, lam * np.logspace(-3, 3, 25))
        Hm = memory.memory_kernel(A, obs, t[::50])
        mem.append({"laplace_rel_err": lap, "kernel_min": float(Hm.min())})
    dm = pd.DataFrame(mem)
    dm.to_csv(f"{out}/exp_c_memory_kernel.csv", index=False)
    summ = {
        "graphs": n_graphs, "seconds": time.time() - t0,
        "max_rel_err_ode": df.rel_err_ode.max(), "max_rel_err_finite_horizon": df.rel_err_finite_horizon.max(),
        "max_rel_err_grad": df.rel_err_grad_fd.max(),
        "median_rel_err_grad": df.rel_err_grad_fd.median(),
        "max_rel_err_sm": df.rel_err_sm.max(), "max_den_vs_det": df.den_vs_det.max(),
        "unstable_after_delete": int((~df.stable_after).sum()),
        "den_nonpos_iff_unstable": bool(((df.sm_den <= 1e-12) == (~df.stable_after)).all()),
        "max_rel_err_woodbury": df.rel_err_woodbury.max(),
        "max_removal_sensitivity": df.removal_sens_max.max(),
        "max_pure_removal_violation": df.pure_removal_violation.max(),
        "max_decomp_rel_residual": df.decomp_rel_residual.max(),
        "min_decomp_part": df.decomp_min_part.min(),
        "tail_bound_valid": bool((df.tail_exact_K20 <= df.tail_bound_K20 * (1 + 1e-9)).all()),
        "median_bound_over_exact": float((df.tail_bound_K20 / df.tail_exact_K20.clip(lower=1e-300)).median()),
        "memory_laplace_max_rel_err": dm.laplace_rel_err.max(), "memory_kernel_min": dm.kernel_min.min(),
        **{f"sympy:{k}": v for k, v in checks.items()},
        "dT_db_general_initial": dT2, "dJ_db_unequal_volumes": dJc,
    }
    pd.Series(summ).to_csv(f"{out}/exp_c_summary.csv")
    return df, summ
