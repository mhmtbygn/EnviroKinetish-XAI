"""Experiment S: cross-language verification of the MATLAB/Octave functions
against the Python implementation (risk potentials, cumulative burdens, edge
gradients, Sherman-Morrison, exact RPKD and exact robust potentials)."""
import os
import subprocess

import numpy as np
import pandas as pd

from envirokinetish import fuzzy, kinetics as kn, paradox, rpkd


def run(matlab_dir, n_cases=50, seed=17):
    rng = np.random.default_rng(seed)
    cases = []
    lines = [str(n_cases)]
    for c in range(n_cases):
        n = int(rng.integers(3, 9))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.2, 0.6))
        m0 = rng.random(n); W = np.c_[np.ones(n), rng.random(n)]
        E = kn.edge_list(K); i, j = E[int(rng.integers(len(E)))]
        delta = 0.5 * K[i, j]
        keep = sorted(rng.choice(n, max(2, n // 2), replace=False).tolist())
        cases.append((K, d, m0, W, (i, j), delta, keep))
        lines += [str(n), " ".join(f"{x:.17g}" for x in K.ravel()), " ".join(f"{x:.17g}" for x in d),
                  " ".join(f"{x:.17g}" for x in m0), " ".join(f"{x:.17g}" for x in W.ravel()),
                  f"{i + 1} {j + 1}", f"{delta:.17g}", str(len(keep)), " ".join(str(k + 1) for k in keep)]
    open(os.path.join(matlab_dir, "crosscheck_cases.txt"), "w").write("\n".join(lines) + "\n")
    proc = subprocess.run(["octave", "--no-gui", "--quiet", "--eval", "ek_crosscheck"], cwd=matlab_dir,
                          capture_output=True, text=True, timeout=600)
    ver = subprocess.run(["octave", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    rows_oct = [np.array(l.split(), float) for l in open(os.path.join(matlab_dir, "crosscheck_octave.txt"))]
    rows = []
    for (K, d, m0, W, (i, j), delta, keep), o in zip(cases, rows_oct):
        n = len(d); A = kn.state_matrix(K, d)
        R = kn.resolvent(A); P = R.T @ W; z = R @ m0
        S = (P[j] - P[i]) * z[i]
        K2 = K.copy(); K2[i, j] += delta
        dJ = W[:, 1] @ (kn.resolvent(kn.state_matrix(K2, d)) @ m0) - W[:, 1] @ z
        red = rpkd.schur_distill(A, m0, W, keep)
        Jred = red["W_red"].T @ np.linalg.solve(-red["A_red"], red["m_red"]) + red["J0"]
        Plo = fuzzy.potential_range(0.8 * K, 1.2 * K, 0.8 * d, 1.2 * d, W[:, 1], maximize=False)[0]
        Phi = fuzzy.potential_range(0.8 * K, 1.2 * K, 0.8 * d, 1.2 * d, W[:, 1], maximize=True)[0]
        py = np.r_[P[:, 0], P[:, 1], z, S, dJ]
        k = 0
        Po = o[k:k + 2 * n]; k += 2 * n; zo = o[k:k + n]; k += n; So = o[k:k + 2]; k += 2
        dJo = o[k]; k += 1; den = o[k]; k += 1; Jro = o[k:k + 2]; k += 2; Plo_o = o[k:k + n]; k += n; Phi_o = o[k:k + n]
        rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
        rows.append(dict(n=n, err_P=rel(Po, np.r_[P[:, 0], P[:, 1]]), err_z=rel(zo, z), err_grad=rel(So, S),
                         err_SM=rel(np.array([dJo]), np.array([dJ])), err_RPKD=rel(Jro, Jred),
                         err_robust_lo=rel(Plo_o, Plo), err_robust_hi=rel(Phi_o, Phi)))
    df = pd.DataFrame(rows)
    return df, ver, proc.returncode
