"""Experiments G-I on an illustrative multilayer environmental connectome.

The rate constants below are order-of-magnitude illustrative values chosen for a
synthetic benchmark (1/day); they are NOT calibrated to any real site."""
import itertools
import time

import numpy as np
import pandas as pd

from envirokinetish import decomposition as dc
from envirokinetish import eix, features, fuzzy
from envirokinetish import kinetics as kn
from envirokinetish import memory

NODES = ["AIR", "SW", "SPM", "SED", "DSED", "TS", "DS", "GW", "GWM", "VEG", "AQB", "TEB", "MIC", "WWTP",
         "SW_D", "SED_D", "GW_D", "AQB_D"]
GROUP = {"AIR": "Atmosphere", "SW": "Water", "SPM": "Water", "WWTP": "Water", "SED": "Sediment", "DSED": "Sediment",
         "TS": "Soil", "DS": "Soil", "MIC": "Soil", "GW": "Groundwater", "GWM": "Groundwater",
         "VEG": "Biota", "AQB": "Biota", "TEB": "Biota",
         "SW_D": "Daughter", "SED_D": "Daughter", "GW_D": "Daughter", "AQB_D": "Daughter"}
HIDDEN = {"DSED", "GWM"}
SENSORS = {"AIR", "SW", "GW", "SW_D", "GW_D"}
# (from, to, rate, layer)
EDGES = [
    ("AIR", "SW", 0.05, "L2"), ("AIR", "TS", 0.08, "L2"), ("SW", "AIR", 0.02, "L2"), ("TS", "AIR", 0.005, "L2"),
    ("TS", "SW", 0.004, "L1"), ("TS", "DS", 0.01, "L1"), ("DS", "GW", 0.005, "L1"), ("GW", "SW", 0.002, "L1"),
    ("SW", "WWTP", 0.03, "L1"), ("WWTP", "SW", 0.5, "L1"), ("DS", "TS", 0.001, "L1"),
    ("SW", "SPM", 0.2, "L3"), ("SPM", "SW", 0.1, "L3"), ("SPM", "SED", 0.05, "L3"), ("SED", "SW", 0.004, "L3"),
    ("SED", "DSED", 0.002, "L3"), ("DSED", "SED", 0.0005, "L3"), ("GW", "GWM", 0.01, "L3"), ("GWM", "GW", 0.001, "L3"),
    ("SW", "AQB", 0.01, "L4"), ("AQB", "SW", 0.05, "L4"), ("TS", "VEG", 0.003, "L4"), ("VEG", "TS", 0.01, "L4"),
    ("VEG", "TEB", 0.002, "L4"), ("TEB", "TS", 0.02, "L4"), ("AQB", "TEB", 0.001, "L4"), ("SED", "AQB", 0.002, "L4"),
    ("TS", "MIC", 0.01, "L5"), ("MIC", "TS", 0.005, "L5"),
    ("SW", "SW_D", 0.006, "L5"), ("SED", "SED_D", 0.0018, "L5"), ("GW", "GW_D", 0.0003, "L5"),
    ("SW_D", "SED_D", 0.02, "L3"), ("SED_D", "SW_D", 0.005, "L3"), ("SW_D", "AQB_D", 0.01, "L4"),
    ("AQB_D", "SW_D", 0.03, "L4"), ("GW_D", "SW_D", 0.002, "L1"),
]
REMOVAL = {"AIR": 0.1, "SW": 0.05 + 0.004, "SPM": 0.0, "SED": 0.0005 + 0.0012, "DSED": 0.0, "TS": 0.002, "DS": 0.0005,
           "GW": 0.0002 + 0.0002, "GWM": 0.0, "VEG": 0.005, "AQB": 0.01, "TEB": 0.01, "MIC": 0.02, "WWTP": 0.4,
           "SW_D": 0.05, "SED_D": 0.0005, "GW_D": 0.0002, "AQB_D": 0.01}
YIELD = 0.6  # transformation yield on a conserved-moiety basis; (1 - yield) is mineralized (genuine removal)
METRICS = ["Total persistence", "Surface-water exposure", "Biota exposure", "Toxicity-weighted burden", "Groundwater exposure"]
INTERVENTIONS = {
    "I1 Dredging (SED removal)": ([], [("SED", 0.01)], 5),
    "I2 Flocculation (SPM->SED x3)": ([("SPM", "SED", 2.0)], [], 2),
    "I3 Aeration (SW->AIR x5)": ([("SW", "AIR", 4.0)], [], 3),
    "I4 Biostimulation (SW->SW_D x4)": ([("SW", "SW_D", 3.0)], [], 2),
    "I5 Pump-and-treat (GW removal)": ([], [("GW", 0.01)], 6),
    "I6 WWTP upgrade (removal x2)": ([], [("WWTP", 0.4)], 4),
    "I7 Capping (SED->SW x0.2)": ([("SED", "SW", -0.8)], [], 4),
    "I8 Riparian buffer (TS->SW x0.3)": ([("TS", "SW", -0.7)], [], 1),
}


def build():
    n = len(NODES); ix = {v: k for k, v in enumerate(NODES)}
    K = np.zeros((n, n)); layer = {}
    for a, b, r, L in EDGES:
        K[ix[a], ix[b]] = r; layer[(ix[a], ix[b])] = L
    d = np.array([REMOVAL[v] for v in NODES])
    W = np.zeros((n, 5))
    W[:, 0] = 1.0
    W[[ix["SW"], ix["SW_D"]], 1] = 1.0
    W[[ix["AQB"], ix["TEB"], ix["AQB_D"]], 2] = 1.0
    W[:, 3] = [5.0 if v.endswith("_D") else 1.0 for v in NODES]
    W[[ix["GW"], ix["GW_D"]], 4] = 1.0
    m0 = np.zeros(n); m0[ix["SW"]] = 1.0
    return K, d, W, m0, ix, layer


def to_changes(spec, K, d, ix):
    edges, rem, cost = spec
    ch = [(ix[a], ix[b], f * K[ix[a], ix[b]]) for a, b, f in edges]
    rm = [(ix[v], x if v != "WWTP" else x) for v, x in rem]
    return ch, rm, cost


def apply(K, d, ch, rm):
    K2 = K.copy(); d2 = d.copy()
    for i, j, de in ch:
        K2[i, j] += de
    for i, x in rm:
        d2[i] += x
    return K2, d2


def run(out, seed=3):
    rng = np.random.default_rng(seed)
    K, d, W, m0, ix, layer = build()
    n = len(NODES)
    A = kn.state_matrix(K, d)
    assert kn.is_metzler(A) and kn.is_stable(A)
    R = kn.resolvent(A); z = R @ m0; J = W.T @ z
    P = R.T @ W
    E = kn.edge_list(K)
    S, _ = kn.edge_sensitivity(A, m0, W, E)
    elas = S * np.array([K[i, j] for i, j in E])[:, None] / J[None, :]
    edf = pd.DataFrame([{"from": NODES[i], "to": NODES[j], "layer": layer[(i, j)], "rate": K[i, j],
                         **{f"g_{m}": P[j, l] - P[i, l] for l, m in enumerate(METRICS)},
                         **{f"elasticity_{m}": elas[q, l] for l, m in enumerate(METRICS)}}
                        for q, (i, j) in enumerate(E)])
    sgn = np.sign(elas)
    edf["risk_migration_edge"] = (sgn.max(1) > 0) & (sgn.min(1) < 0)
    edf.to_csv(f"{out}/exp_g_connectome_edges.csv", index=False)
    base = {"J": dict(zip(METRICS, J)), "z": dict(zip(NODES, z))}
    obs = [ix[v] for v in NODES if v not in HIDDEN]
    base["memory_index"] = memory.memory_index(A, obs)
    base["memory_time_d"] = memory.memory_time(A, obs)
    base["hidden_share"] = float(z[[ix[v] for v in HIDDEN]].sum() / z.sum())
    # ---- motif decomposition for each metric
    t0 = time.time()
    decs = [dc.motif_decomposition(A, m0, W[:, l]) for l in range(5)]
    dec_time = time.time() - t0
    mrows = []
    for l, Dd in enumerate(decs):
        row = {"metric": METRICS[l], "J": Dd["J"], "J0": Dd["J0"], "other_lib": sum(Dd["library"].values()),
               "other_big": Dd["big"], "residual": Dd["residual"], "states": Dd["n_states"]}
        row.update({k: Dd["motif"].get(k, 0.0) for k in [f"M{r:02d}" for r in range(1, 33)]})
        mrows.append(row)
    mdf = pd.DataFrame(mrows)
    mdf.to_csv(f"{out}/exp_g_motif_decomposition.csv", index=False)
    # ---- features and the 32 x 32 motif interaction matrix (surface-water exposure)
    tgrid = np.linspace(0, 2000, 201)
    hidden = np.array([v in HIDDEN for v in NODES])
    f, mask, _ = features.extract(K, d, m0, W[:, 1], tgrid, sensors=[ix[v] for v in SENSORS], inputs=[ix["SW"]],
                                  hidden=hidden, decomposition=decs[1])
    names = features.names()
    pd.DataFrame({"feature": names, "value": f, "defined": mask}).to_csv(f"{out}/exp_g_features_1008.csv", index=False)
    Imat = np.full((32, 32), np.nan)
    for p, (a, b) in enumerate(features.PAIRS):
        Imat[a, b] = Imat[b, a] = f[512 + p]
    np.save(f"{out}/exp_g_interaction_matrix.npy", Imat)
    # finite-difference check of a few motif interactions (scaling x(1+-h))
    # ---- robust (IT2 fuzzy) classes
    rob = []
    for label, (su_k, sl_k, su_d, sl_d) in {"wide (rates 30/15 %, removal 40/20 %)": (0.30, 0.15, 0.40, 0.20),
                                           "narrow (rates 10/5 %, removal 15/7.5 %)": (0.10, 0.05, 0.15, 0.075)}.items():
        fK = {(i, j): fuzzy.IT2TFN(K[i, j], su_k, sl_k) for i, j in E}
        fd = {i: fuzzy.IT2TFN(d[i], su_d, sl_d) for i in range(n) if d[i] > 0}
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            for which in ("umf", "lmf"):
                if which == "lmf" and alpha > 0.8:
                    continue
                box = fuzzy.alpha_box(K, d, fK, fd, alpha, which)
                ob = fuzzy.outer_bounds(*box, W)
                gmin, gmax = fuzzy.inner_bounds(*box, W, rng, n_samples=150, vertices=False)
                amb = sum(1 for (i, j) in E if np.any((gmin[i, j] < 0) & (gmax[i, j] > 0)))
                if ob is None:
                    rob.append({"footprint": label, "alpha": alpha, "mf": which, "certified": False,
                                "inner_sign_ambiguous_edges": amb}); continue
                cls = fuzzy.classify(ob["g_lo"], ob["g_hi"], E)
                cnt = pd.Series(list(cls.values())).value_counts().to_dict()
                tight = float(np.median([(ob["g_hi"][i, j] - ob["g_lo"][i, j]).max() /
                                         max((gmax[i, j] - gmin[i, j]).max(), 1e-300) for i, j in E]))
                rob.append({"footprint": label, "alpha": alpha, "mf": which, "certified": True, **cnt,
                            "inner_sign_ambiguous_edges": amb, "median_outer_over_inner_width": tight})
                if label.startswith("narrow") and alpha == 0.0 and which == "umf":
                    edf["robust_class_narrow_umf0"] = [cls[e] for e in E]
    rdf = pd.DataFrame(rob)
    rdf.to_csv(f"{out}/exp_h_fuzzy_classes.csv", index=False)
    edf.to_csv(f"{out}/exp_g_connectome_edges.csv", index=False)
    # ---- EIX for each single intervention
    expl, irows = {}, []
    for name, spec in INTERVENTIONS.items():
        ch, rm, cost = to_changes(spec, K, d, ix)
        rep = eix.explain(K, d, m0, W, ch, rm, names=NODES, metric_names=METRICS)
        K2, d2 = apply(K, d, ch, rm)
        A2 = kn.state_matrix(K2, d2)
        tt = np.linspace(0, 400, 401)
        M1 = kn.simulate(A, m0, tt); M2 = kn.simulate(A2, m0, tt)
        peak_up = [NODES[k] for k in range(n) if M2[:, k].max() > M1[:, k].max() * (1 + 1e-6)]
        expl[name] = eix.render(rep)
        irows.append({"intervention": name, "cost": cost,
                      **{f"dJ_{m['name']}": m["dJ"] for m in rep["metrics"]},
                      **{f"rel_{m['name']}": m["dJ"] / m["J"] for m in rep["metrics"]},
                      "P1": rep["paradox"]["P1_purification"], "P3": rep["paradox"]["P3_risk_migration"],
                      "P4": bool(rep["dT"] < 0 and len(peak_up) > 0), "peak_up": ",".join(peak_up),
                      "compartments_up": ",".join(NODES[k] for k in rep["compartments_up"]),
                      "max_completeness_err": max(m["completeness_error"] for m in rep["metrics"]),
                      "max_motif_completeness_err": max(m["motif_completeness_error"] for m in rep["metrics"])})
    idf = pd.DataFrame(irows)
    idf.to_csv(f"{out}/exp_i_interventions.csv", index=False)
    with open(f"{out}/exp_i_eix_explanations.txt", "w") as fh:
        for k, v in expl.items():
            fh.write(f"== {k}\n{v}\n\n")
    # ---- combinations: Pareto front, pairwise interaction Psi, minimal sets
    names_I = list(INTERVENTIONS)
    combo = []
    for mask_ in itertools.product([0, 1], repeat=len(names_I)):
        ch, rm, cost = [], [], 0
        for b, nm in zip(mask_, names_I):
            if b:
                c1, r1, c0 = to_changes(INTERVENTIONS[nm], K, d, ix)
                ch += c1; rm += r1; cost += c0
        K2, d2 = apply(K, d, ch, rm)
        J2 = W.T @ (kn.resolvent(kn.state_matrix(K2, d2)) @ m0)
        combo.append({"set": "+".join(nm.split()[0] for b, nm in zip(mask_, names_I) if b) or "none",
                      "size": sum(mask_), "cost": cost, **{m: J2[l] / J[l] for l, m in enumerate(METRICS)}})
    cdf = pd.DataFrame(combo)
    obj = ["Surface-water exposure", "Toxicity-weighted burden", "Groundwater exposure", "cost"]
    V = cdf[obj].values
    nd = np.array([not np.any(np.all(V <= V[k], 1) & np.any(V < V[k], 1)) for k in range(len(V))])
    cdf["pareto"] = nd
    cdf["no_metric_worse"] = (cdf[METRICS] <= 1 + 1e-12).all(1)
    cdf.to_csv(f"{out}/exp_i_combinations.csv", index=False)
    psi = np.zeros((len(names_I), len(names_I), 5))
    single = {r["set"]: r for r in combo if r["size"] <= 1}
    for a, b in itertools.combinations(range(len(names_I)), 2):
        key = "+".join(sorted([names_I[a].split()[0], names_I[b].split()[0]], key=lambda s: int(s[1:])))
        row = cdf[cdf.set == key].iloc[0]
        for l, m in enumerate(METRICS):
            psi[a, b, l] = psi[b, a, l] = J[l] * (row[m] - single[names_I[a].split()[0]][m] - single[names_I[b].split()[0]][m] + 1)
    np.save(f"{out}/exp_i_psi.npy", psi)
    # ---- EIX vs exact Shapley on the joint intervention I2+I3+I4+I7+I8 (edge changes)
    joint = []
    for nm in ["I2 Flocculation (SPM->SED x3)", "I3 Aeration (SW->AIR x5)", "I4 Biostimulation (SW->SW_D x4)",
               "I7 Capping (SED->SW x0.2)", "I8 Riparian buffer (TS->SW x0.3)"]:
        joint += to_changes(INTERVENTIONS[nm], K, d, ix)[0]
    K2, d2 = apply(K, d, joint, [])
    A2 = kn.state_matrix(K2, d2)
    cmp_rows = []
    for l in range(5):
        w = W[:, l]
        att = {s: kn.exact_attribution(A, A2, m0, w, joint, scheme=s) for s in ("forward", "reverse", "symmetric")}
        t1 = time.time(); phi, nev = eix.shapley_exact(K, d, m0, w, joint); ts = time.time() - t1
        S1, _ = kn.edge_sensitivity(A, m0, w, [(i, j) for i, j, _ in joint])
        lin = S1[:, 0] * np.array([de for _, _, de in joint])
        dJ = float(w @ (kn.resolvent(A2) - R) @ m0)
        for q, (i, j, de) in enumerate(joint):
            cmp_rows.append({"metric": METRICS[l], "edge": f"{NODES[i]}->{NODES[j]}", "delta": de,
                             "forward": att["forward"][(i, j)], "reverse": att["reverse"][(i, j)],
                             "symmetric": att["symmetric"][(i, j)], "shapley": phi[q], "first_order": lin[q], "dJ": dJ,
                             "shapley_evals": nev, "shapley_seconds": ts})
    sdf = pd.DataFrame(cmp_rows)
    sdf.to_csv(f"{out}/exp_i_eix_vs_shapley.csv", index=False)
    # ---- explanation stability under +-10% multiplicative parameter noise
    stab = []
    sym0 = sdf[sdf.metric == METRICS[1]].symmetric.values
    for r_ in range(50):
        Kp = K * np.exp(rng.normal(0, 0.1, K.shape)) * (K > 0); dp = d * np.exp(rng.normal(0, 0.1, n))
        jointp = [(i, j, de / K[i, j] * Kp[i, j]) for i, j, de in joint]
        K2p, d2p = apply(Kp, dp, jointp, [])
        att = kn.exact_attribution(kn.state_matrix(Kp, dp), kn.state_matrix(K2p, d2p), m0, W[:, 1], jointp)
        v = np.array([att[(i, j)] for i, j, _ in jointp])
        from scipy.stats import spearmanr
        stab.append({"rep": r_, "spearman": spearmanr(v, sym0)[0], "sign_agreement": float(np.mean(np.sign(v) == np.sign(sym0)))})
    pd.DataFrame(stab).to_csv(f"{out}/exp_i_eix_stability.csv", index=False)
    # ---- counterfactual validity: first-order sign prediction vs exact finite effect for every edge (x2 and x0.5)
    cf = []
    for q, (i, j) in enumerate(E):
        for fac in (2.0, 0.5):
            de = (fac - 1) * K[i, j]
            for l in range(5):
                ex, den = kn.finite_edge_change(A, m0, W[:, l], i, j, de)
                cf.append({"edge": f"{NODES[i]}->{NODES[j]}", "factor": fac, "metric": METRICS[l],
                           "pred_sign": np.sign(S[q, l] * de), "exact_sign": np.sign(ex), "exact": ex})
    cfd = pd.DataFrame(cf)
    cfd.to_csv(f"{out}/exp_i_counterfactual.csv", index=False)
    summary = {"nodes": n, "edges": len(E), "decomposition_seconds_5_metrics": dec_time,
               "max_decomp_rel_residual": float(max(abs(Dd["residual"]) / Dd["J"] for Dd in decs)),
               "memory_index": base["memory_index"], "memory_time_d": base["memory_time_d"],
               "hidden_share": base["hidden_share"],
               "risk_migration_edges": int(edf.risk_migration_edge.sum()),
               "counterfactual_sign_agreement": float(np.mean(cfd.pred_sign == cfd.exact_sign)),
               "pareto_sets": int(nd.sum()),
               "sets_no_metric_worse": int(cdf.no_metric_worse.sum()),
               "eix_stability_spearman_median": float(pd.DataFrame(stab).spearman.median()),
               "features_defined": int(mask.sum())}
    pd.Series(summary).to_csv(f"{out}/exp_ghi_summary.csv")
    return dict(K=K, d=d, W=W, m0=m0, E=E, P=P, S=S, elas=elas, edf=edf, mdf=mdf, Imat=Imat, rdf=rdf,
                idf=idf, cdf=cdf, psi=psi, sdf=sdf, expl=expl, summary=summary, base=base, layer=layer, f=f, mask=mask)
