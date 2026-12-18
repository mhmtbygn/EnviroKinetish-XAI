"""Experiment J: computational scalability of the exact motif decomposition."""
import time

import numpy as np
import pandas as pd

from envirokinetish import decomposition as dc
from envirokinetish import kinetics as kn


def sparse_graph(rng, n, out_deg=2.0):
    """Ring backbone plus random chords (mean out-degree ~ out_deg), removal at 30 % of nodes."""
    K = np.zeros((n, n))
    for i in range(n):
        K[i, (i + 1) % n] = 10 ** rng.uniform(-1, 0)
    extra = int((out_deg - 1) * n)
    while extra > 0:
        i, j = rng.integers(n, size=2)
        if i != j and K[i, j] == 0:
            K[i, j] = 10 ** rng.uniform(-1.5, 0); extra -= 1
    d = np.where(rng.random(n) < 0.3, 10 ** rng.uniform(-2, -0.5, n), 0.0)
    d[0] = max(d[0], 0.05)
    return K, d


def run(out, sizes=(5, 10, 15, 20, 30, 40, 60), reps=3, seed=9, time_cap=120.0):
    rng = np.random.default_rng(seed)
    rows = []
    for config in (("point source, out-degree 2", 2.0, "point"), ("distributed source, out-degree 3", 3.0, "uniform")):
      cname, deg, mode = config
      capped = False
      for n in sizes:
        if capped:
            break
        for r in range(reps):
            K, d = sparse_graph(rng, n, out_deg=deg)
            A = kn.state_matrix(K, d)
            m0 = np.zeros(n); m0[0] = 1; w = np.ones(n)
            if mode == "uniform":
                m0 = np.ones(n) / n
            t0 = time.time(); R = kn.resolvent(A); J = w @ R @ m0; t_res = time.time() - t0
            t0 = time.time(); D = dc.motif_decomposition(A, m0, w); t_dp = time.time() - t0
            # walk-length needed by the certified bound for 1e-6 relative tail
            Q, c, h = dc.walk_quantities(A, w)
            N = np.linalg.inv(np.eye(n) - Q); y = np.ones(n) @ N; gamma = 1 - 1 / y.max()
            pref = np.max(c / y) * (y @ m0) / (1 - gamma)
            Kreq = int(np.ceil(np.log(1e-6 * J / pref) / np.log(gamma))) if pref > 1e-6 * J else 0
            rows.append({"config": cname, "n": n, "rep": r, "edges": int((K > 0).sum()), "t_resolvent_s": t_res, "t_decomposition_s": t_dp,
                         "states": D["n_states"], "rel_residual": abs(D["residual"]) / J,
                         "share_J0": D["J0"] / J, "share_dictionary": sum(D["motif"].values()) / J,
                         "share_library": sum(D["library"].values()) / J, "share_big": D["big"] / J,
                         "K_certified_1e-6": Kreq, "gamma": gamma})
            if t_dp > time_cap:
                capped = True
                break
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_j_scalability.csv", index=False)
    return df
