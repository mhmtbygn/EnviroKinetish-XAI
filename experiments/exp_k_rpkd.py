"""Experiment K: Risk-Preserving Kinetic Distillation (RPKD).

K1  exact Schur distillation on random graphs: risk, potentials, cumulative
    burdens and every retained-edge / retained-removal intervention preserved;
    time-course (peak) mismatch reported separately.
K2  exact distillation of the illustrative connectome to sensors + intervention
    endpoints.
K3  certified potential-guided lumping on watershed networks (n up to 10,000),
    compared with structure-only lumping."""
import time

import numpy as np
import pandas as pd

from envirokinetish import kinetics as kn, largegraph as lg, paradox, rpkd


def k1_random(n_graphs=500, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_graphs):
        n = int(rng.integers(6, 31))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.1, 0.5))
        m0 = rng.random(n) * (rng.random(n) < 0.4); m0[rng.integers(n)] += 1.0
        W = np.c_[np.ones(n), (rng.random(n) < 0.3).astype(float) + 1e-3]
        ks = int(rng.integers(2, max(3, n // 2)))
        keep = sorted(rng.choice(n, ks, replace=False).tolist())
        t0 = time.perf_counter()
        red = rpkd.schur_distill(A, m0, W, keep)
        t_red = time.perf_counter() - t0
        Ar = red["A_red"]
        R = kn.resolvent(A); z = R @ m0; P = R.T @ W; J = W.T @ z
        Rr = kn.resolvent(Ar); Jr = red["W_red"].T @ Rr @ red["m_red"] + red["J0"]
        err_J = float(np.max(np.abs(Jr - J) / J))
        err_P = float(np.max(np.abs(Rr.T @ red["W_red"] - P[keep]) / np.maximum(P[keep], 1e-300)))
        err_z = float(np.max(np.abs(Rr @ red["m_red"] - z[keep]) / np.maximum(np.abs(z[keep]).max(), 1e-300)))
        metz = kn.is_metzler(Ar) and kn.is_stable(Ar)
        Kr, dr = rpkd.reduced_rates(Ar)
        # every retained-edge intervention (existing or new) and every retained removal
        sign_ok = 0; n_int = 0; err_int = 0.0; err_int_J = 0.0
        for a in keep:
            for b in keep:
                if a == b:
                    continue
                delta = 0.5 * (K[a, b] if K[a, b] > 0 else 0.1)
                K2 = K.copy(); K2[a, b] += delta
                dJ = W.T @ (kn.resolvent(kn.state_matrix(K2, d)) @ m0) - J
                ia, ib = keep.index(a), keep.index(b)
                Kr2 = Kr.copy(); Kr2[ia, ib] += delta
                dJr = red["W_red"].T @ (kn.resolvent(kn.state_matrix(Kr2, dr)) @ red["m_red"]) + red["J0"] - Jr
                n_int += 1
                scale = np.maximum(np.abs(dJ), 1e-12 * J)
                err_int = max(err_int, float(np.max(np.abs(dJr - dJ) / scale)))
                err_int_J = max(err_int_J, float(np.max(np.abs(dJr - dJ) / J)))
                sign_ok += int(np.all((np.abs(dJ) < 1e-10 * J) | (np.sign(dJr) == np.sign(dJ))))
        for a in keep:
            d2 = d.copy(); d2[a] += 0.05
            dJ = W.T @ (kn.resolvent(kn.state_matrix(K, d2)) @ m0) - J
            dr2 = dr.copy(); dr2[keep.index(a)] += 0.05
            dJr = red["W_red"].T @ (kn.resolvent(kn.state_matrix(Kr, dr2)) @ red["m_red"]) + red["J0"] - Jr
            n_int += 1
            scale = np.maximum(np.abs(dJ), 1e-12 * J)
            err_int = max(err_int, float(np.max(np.abs(dJr - dJ) / scale)))
            err_int_J = max(err_int_J, float(np.max(np.abs(dJr - dJ) / J)))
            sign_ok += int(np.all((np.abs(dJ) < 1e-10 * J) | (np.sign(dJr) == np.sign(dJ))))
        # time-domain mismatch: retained burden peak with all mass injected as m_red at t=0
        tg = np.linspace(0, 20 / -kn.spectral_abscissa(A), 400)
        Mf = kn.simulate(A, m0, tg)[:, keep]; Mr = kn.simulate(Ar, red["m_red"], tg)
        peak_err = float(np.max(np.abs(Mr.max(0) - Mf.max(0)) / np.maximum(Mf.max(0), 1e-300)))
        rows.append(dict(graph=g, n=n, kept=ks, compression=n / ks, err_J=err_J, err_P=err_P, err_z=err_z,
                         metzler_hurwitz=metz, interventions=n_int, sign_agree=sign_ok, err_intervention=err_int, err_intervention_relJ=err_int_J,
                         peak_rel_mismatch=peak_err, time_s=t_red))
    return pd.DataFrame(rows)


def k2_connectome():
    from exp_ghi_connectome import build, NODES, SENSORS, INTERVENTIONS, to_changes
    K, d, W, m0, ix, layer = build()
    A = kn.state_matrix(K, d)
    keep = set(ix[v] for v in SENSORS) | {ix["SW"]}
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        for i, j, _ in ch:
            keep |= {i, j}
        for i, _ in rm:
            keep.add(i)
    keep = sorted(keep)
    red = rpkd.schur_distill(A, m0, W, keep)
    Ar = red["A_red"]; Kr, dr = rpkd.reduced_rates(Ar)
    R = kn.resolvent(A); J = W.T @ R @ m0
    Rr = kn.resolvent(Ar); Jr = red["W_red"].T @ Rr @ red["m_red"] + red["J0"]
    rows = []
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        K2 = K.copy(); d2 = d.copy()
        Kr2 = Kr.copy(); dr2 = dr.copy()
        for i, j, de in ch:
            K2[i, j] += de; Kr2[keep.index(i), keep.index(j)] += de
        for i, x in rm:
            d2[i] += x; dr2[keep.index(i)] += x
        dJ = W.T @ kn.resolvent(kn.state_matrix(K2, d2)) @ m0 - J
        dJr = red["W_red"].T @ kn.resolvent(kn.state_matrix(Kr2, dr2)) @ red["m_red"] + red["J0"] - Jr
        rows.append(dict(intervention=name, max_rel_err=float(np.max(np.abs(dJr - dJ) / np.abs(J))),
                         signs_equal=bool(np.all(np.sign(dJ) == np.sign(dJr))),
                         **{f"dJ_full_{l}": dJ[l] for l in range(W.shape[1])}))
    df = pd.DataFrame(rows)
    info = dict(n=len(NODES), kept=len(keep), kept_nodes=",".join(NODES[k] for k in keep),
                eliminated=",".join(NODES[k] for k in range(len(NODES)) if k not in keep),
                err_J=float(np.max(np.abs(Jr - J) / J)))
    return df, info, (Kr, dr, keep)


def _setup(kind, n_target, seed):
    rng = np.random.default_rng(seed + n_target)
    if kind == "watershed":
        M, _ = lg.watershed(n_target // 5, rng)
        n = M.n; src = 5 * (n // 5 - 1)
        W = np.zeros((n, 3)); W[:, 0] = 1.0; W[3, 1] = 1.0; W[0, 2] = 1.0
        keep = [0, 1, 2, 3, 4, src]
    else:
        M = lg.random_geometric(n_target, rng)
        n = M.n
        from scipy.sparse.csgraph import connected_components
        import scipy.sparse as sp
        G = sp.csr_matrix((np.ones(len(M.src)), (M.src, M.dst)), shape=(n, n))
        nc, lab = connected_components(G, directed=True, connection="strong")
        big = np.argmax(np.bincount(lab))
        src = int(np.nonzero(lab == big)[0][0])          # source inside the largest strong component
        M.factor(); z0 = M.z(np.eye(n)[src])
        reach = np.nonzero(z0 > 1e-12 * z0.max())[0]
        rec = int(reach[np.argsort(z0[reach])[len(reach) // 4]])
        W = np.zeros((n, 3)); W[:, 0] = 1.0; W[rec, 1] = 1.0
        W[np.argsort(-z0)[:20], 2] = 1.0
        nb = [int(v) for v in M.dst[M.src == rec]][:4]
        keep = sorted(set([src, rec] + nb))
    m0 = np.zeros(n); m0[src] = 1.0
    return M, m0, W, keep


def k3_distill(sizes=(1000, 2000, 5000, 10000), L_grid=(1, 10, 30, 100, 300, 1000, 3000), seed=5,
               kinds=("watershed", "geometric")):
    rows = []
    for kind in kinds:
        for n_target in sizes:
            M, m0, W, keep = _setup(kind, n_target, seed)
            n = M.n
            t0 = time.perf_counter(); M.factor(); z = M.z(m0); P = M.P(W); t_exact = time.perf_counter() - t0
            J = W.T @ z
            t0 = time.perf_counter(); red = rpkd.schur_distill(M.A, m0, W, keep); t_schur = time.perf_counter() - t0
            Jr = red["W_red"].T @ np.linalg.solve(-red["A_red"], red["m_red"]) + red["J0"]
            Pr = np.linalg.solve(-red["A_red"].T, red["W_red"])
            base = dict(kind=kind, n=n, nnz=M.A.nnz, kept=len(keep), time_lu_solves_s=t_exact,
                        time_exact_schur_s=t_schur, exact_schur_err_J=float(np.max(np.abs(Jr - J) / J)),
                        exact_schur_err_P=float(np.max(np.abs(Pr - P[keep]) / np.maximum(P[keep], 1e-300))))
            for L in L_grid:
                t0 = time.perf_counter()
                o = rpkd.rpkd_L_certificate(M.A, m0, W, keep, L)
                t_L = time.perf_counter() - t0
                row = dict(base, L=L, terms_used=o["terms"], blocks=o["n_blocks"], time_rpkdL_s=t_L, cert_ok=o["cert_ok"])
                for l, nm in enumerate(["total", "receptor", "third"]):
                    row[f"low_ratio_{nm}"] = float(o["J_low"][l] / J[l])
                    row[f"low_valid_{nm}"] = bool(o["J_low"][l] <= J[l] * (1 + 1e-9))
                    if o["cert_ok"]:
                        row[f"hi_ratio_{nm}"] = float(o["J_hi"][l] / J[l])
                        row[f"hi_valid_{nm}"] = bool(o["J_hi"][l] >= J[l] * (1 - 1e-9))
                rows.append(row)
                if o["terms"] < L:
                    break
            # naive aggregation baseline (structural lumping to 100 groups)
            lab = rpkd.structural_groups(M.A, 100, keep)
            A_r, m_r, W_r, Lm, D = rpkd.lump(M.A, m0, W, lab)
            Jl = W_r.T @ np.linalg.solve(-A_r, m_r)
            rows.append(dict(base, L=-1, method="naive lumping (100 groups)",
                             **{f"low_ratio_{nm}": float(Jl[l] / J[l]) for l, nm in enumerate(["total", "receptor", "third"])}))
    return pd.DataFrame(rows)


def _traj(A, m0, t):
    from scipy.linalg import expm
    dt = t[1] - t[0]
    P = expm(A * dt); x = np.asarray(m0, float).copy(); out = [x.copy()]
    for _ in range(len(t) - 1):
        x = P @ x; out.append(x.copy())
    return np.array(out)


def _time_metrics(Yf, Yr, t):
    """Per column: peak relative error, peak-time error (relative), L1 relative
    error, late-tail relative error (t > 3 t_peak), rebound agreement."""
    res = []
    for c in range(Yf.shape[1]):
        yf, yr = Yf[:, c], Yr[:, c]
        if yf.max() <= 1e-14 * max(np.abs(Yf).max(), 1e-300):
            continue
        ip_f, ip_r = int(np.argmax(yf)), int(np.argmax(yr))
        tp = max(t[ip_f], t[1])
        late = t > 3 * tp
        tail = float(np.abs(np.trapezoid(yr[late], t[late]) - np.trapezoid(yf[late], t[late])) / max(np.trapezoid(yf[late], t[late]), 1e-300)) if late.sum() > 2 else np.nan
        # rebound: a later local maximum after the first decline (re-contamination)
        def rebound(y):
            dy = np.diff(y); s = np.sign(dy[np.abs(dy) > 1e-12 * y.max()])
            return int(np.sum((s[:-1] < 0) & (s[1:] > 0)) > 0) if len(s) > 1 else 0
        res.append(dict(peak_err=abs(yr[ip_r] - yf[ip_f]) / yf[ip_f], tpeak_err=abs(t[ip_r] - t[ip_f]) / tp,
                        L1_err=float(np.trapezoid(np.abs(yr - yf), t) / np.trapezoid(np.abs(yf), t)), tail_err=tail,
                        rebound_full=rebound(yf), rebound_red=rebound(yr)))
    return res


def k4_dynamic(n_graphs=300, seed=31, ks=(1, 2, 3)):
    """RPKD (static), RPKD-M with k moments, and full model: time-domain fidelity
    for retained compartments and receptor outputs; exactness of integrated risk
    and intervention signs; reduced dimension and cost."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_graphs):
        n = int(rng.integers(10, 41))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.1, 0.4))
        m0 = np.zeros(n); src = rng.choice(n, 2, replace=False); m0[src] = rng.random(2) + 0.2
        W = np.c_[np.ones(n), (rng.random(n) < 0.2).astype(float) + 1e-3]
        keep = sorted(set(rng.choice(n, max(3, n // 5), replace=False).tolist()) | set(src.tolist()))
        sa = -kn.spectral_abscissa(A)
        R = kn.resolvent(A); J = W.T @ R @ m0
        tf = min(np.sum(R @ m0) / max(m0.sum(), 1e-300) * 6, 60 / sa)
        t = np.linspace(0, tf, 600)
        t0 = time.perf_counter(); X = _traj(A, m0, t); t_full = time.perf_counter() - t0
        Yf = np.c_[X[:, keep], X @ W]
        variants = {}
        red = rpkd.schur_distill(A, m0, W, keep)
        variants["RPKD (static)"] = (red["A_red"], red["m_red"], red["W_red"], len(keep), red["J0"])
        for k in ks:
            o = rpkd.dynamic_distill(A, m0, W, keep, k)
            variants[f"RPKD-M, {k} moment{'s' if k > 1 else ''}"] = (o["A_r"], o["m_r"], o["W_r"], len(keep) + o["r"], np.zeros(W.shape[1]))
        for name, (Ar, mr, Wr, dim, J0) in variants.items():
            t0 = time.perf_counter(); Xr = _traj(Ar, mr, t); t_red = time.perf_counter() - t0
            Yr = np.c_[Xr[:, :len(keep)], Xr @ Wr]
            Jr = Wr.T @ np.linalg.solve(-Ar, mr) + J0
            met = pd.DataFrame(_time_metrics(Yf, Yr, t))
            # intervention signs on retained transfers (static and dynamic share the same integrated result)
            rows.append(dict(graph=g, n=n, kept=len(keep), variant=name, dim=dim, compression=n / dim, err_J=float(np.max(np.abs(Jr - J) / J)),
                             stable=bool(np.max(np.linalg.eigvals(Ar).real) < 0),
                             peak_err_med=met.peak_err.median(), peak_err_max=met.peak_err.max(), tpeak_err_med=met.tpeak_err.median(),
                             L1_err_med=met.L1_err.median(), tail_err_med=met.tail_err.median(),
                             rebound_agree=float(np.mean(met.rebound_full == met.rebound_red)), rebound_full=int(met.rebound_full.sum()),
                             time_full_s=t_full, time_red_s=t_red))
    return pd.DataFrame(rows)


def k4_connectome(ks=(1, 2, 3)):
    from exp_ghi_connectome import build, NODES, SENSORS, INTERVENTIONS, to_changes
    K, d, W, m0, ix, layer = build()
    A = kn.state_matrix(K, d)
    keep = set(ix[v] for v in SENSORS) | {ix["SW"]}
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        for i, j, _ in ch:
            keep |= {i, j}
        for i, _ in rm:
            keep.add(i)
    keep = sorted(keep)
    t = np.linspace(0, 3000, 1500)
    X = _traj(A, m0, t); Yf = np.c_[X[:, keep], X @ W]
    out = {"t": t, "full": Yf, "keep": [NODES[k] for k in keep]}
    rows = []
    red = rpkd.schur_distill(A, m0, W, keep)
    Xr = _traj(red["A_red"], red["m_red"], t); out["RPKD (static)"] = np.c_[Xr, Xr @ red["W_red"]]
    rows.append(dict(variant="RPKD (static)", dim=len(keep), **pd.DataFrame(_time_metrics(Yf, out["RPKD (static)"], t)).median().to_dict()))
    for k in ks:
        o = rpkd.dynamic_distill(A, m0, W, keep, k)
        Xr = _traj(o["A_r"], o["m_r"], t); Y = np.c_[Xr[:, :len(keep)], Xr @ o["W_r"]]
        out[f"RPKD-M k={k}"] = Y
        Jr = o["W_r"].T @ np.linalg.solve(-o["A_r"], o["m_r"]); J = W.T @ kn.resolvent(A) @ m0
        rows.append(dict(variant=f"RPKD-M, {k} moment(s)", dim=len(keep) + o["r"], err_J=float(np.max(np.abs(Jr - J) / J)),
                         **pd.DataFrame(_time_metrics(Yf, Y, t)).median().to_dict()))
    return pd.DataFrame(rows), out
