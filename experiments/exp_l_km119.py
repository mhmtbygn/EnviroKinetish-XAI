"""Experiment L: KinetiMotif-119, HyperMotif and adaptive motif discovery.

L1  random graphs: share of risk in the 32-motif dictionary vs the complete
    119-class library vs long walks; HyperMotif split of long walks; exactness.
L2  connectome: per-metric KM119 + HyperMotif decomposition and the motif
    change of every intervention; adaptive dictionary (95% coverage)."""
import numpy as np
import pandas as pd

from envirokinetish import hypermotif as hm, kinetics as kn, paradox


def l1_random(n_graphs=2000, seed=21):
    rng = np.random.default_rng(seed)
    table = hm.km119_index()
    alias = {v["id"]: v["alias"] for v in table.values()}
    rows = []; class_tot = {}
    for g in range(n_graphs):
        n = int(rng.integers(4, 11))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.15, 0.6))
        src = int(rng.integers(n)); m0 = np.eye(n)[src]
        z = kn.resolvent(A) @ m0
        cand = [v for v in range(n) if v != src and z[v] > 1e-12 * z.max()]
        rec = int(rng.choice(cand)) if cand else src
        w = np.eye(n)[rec]
        dec = hm.decompose_km119(A, m0, w)
        H = hm.hypermotif(A, m0, w, dec)
        J = dec["J"]
        dic = sum(v for k, v in dec["classes"].items() if alias[k])
        nondic = sum(v for k, v in dec["classes"].items() if not alias[k])
        rows.append(dict(graph=g, n=n, J=J, monad=dec["monad"] / J, dict32=dic / J, km119_nondict=nondic / J,
                         long=dec["big"] / J, residual=abs(dec["residual"]) / J, hyper_residual=abs(H["residual"]) / J,
                         n_classes=len(dec["classes"]), n_scc=H["n_scc"], n_hyper=len(H["signatures"])))
        for k, v in dec["classes"].items():
            class_tot[k] = class_tot.get(k, 0.0) + v / J
        for k, v in H["signatures"].items():
            class_tot[k] = class_tot.get(k, 0.0) + v / J
    df = pd.DataFrame(rows)
    ct = pd.DataFrame([{"class": k, "alias": alias.get(k), "mean_share": v / n_graphs} for k, v in class_tot.items()])
    ct = ct.sort_values("mean_share", ascending=False)
    return df, ct


def l2_connectome():
    from exp_ghi_connectome import build, NODES, INTERVENTIONS, METRICS, to_changes
    K, d, W, m0, ix, layer = build()
    A = kn.state_matrix(K, d)
    table = hm.km119_index(); alias = {v["id"]: v["alias"] for v in table.values()}
    rows = []; base_dec = []
    for l, mname in enumerate(METRICS):
        dec = hm.decompose_km119(A, m0, W[:, l]); H = hm.hypermotif(A, m0, W[:, l], dec)
        base_dec.append((dec, H))
        J = dec["J"]
        top = sorted(dec["classes"].items(), key=lambda kv: -abs(kv[1]))[:5]
        toph = sorted(H["signatures"].items(), key=lambda kv: -abs(kv[1]))[:3]
        rows.append(dict(metric=mname, J=J, monad=dec["monad"] / J,
                         dict32=sum(v for k, v in dec["classes"].items() if alias[k]) / J,
                         km119_nondict=sum(v for k, v in dec["classes"].items() if not alias[k]) / J,
                         long=dec["big"] / J, n_classes=len(dec["classes"]), n_hyper=len(H["signatures"]),
                         residual=abs(dec["residual"]) / J, hyper_residual=abs(H["residual"]) / J,
                         top_classes="; ".join(f"{k}{'(' + alias[k] + ')' if alias[k] else ''}:{v / J:.3f}" for k, v in top),
                         top_hyper="; ".join(f"{k}:{v / J:.3f}" for k, v in toph)))
    mdf = pd.DataFrame(rows)
    # intervention motif changes and adaptive dictionary (surface-water exposure, metric 1)
    items = []; irows = []
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        K2 = K.copy(); d2 = d.copy()
        for i, j, de in ch:
            K2[i, j] += de
        for i, x in rm:
            d2[i] += x
        A2 = kn.state_matrix(K2, d2)
        for l in range(len(METRICS)):
            d0, H0 = base_dec[l]
            d1 = hm.decompose_km119(A2, m0, W[:, l]); H1 = hm.hypermotif(A2, m0, W[:, l], d1)
            ch_ = {k: d1["classes"].get(k, 0) - d0["classes"].get(k, 0) for k in set(d0["classes"]) | set(d1["classes"])}
            ch_["monad"] = d1["monad"] - d0["monad"]
            for k in set(H0["signatures"]) | set(H1["signatures"]):
                ch_[k] = H1["signatures"].get(k, 0) - H0["signatures"].get(k, 0)
            dJ = d1["J"] - d0["J"]
            items.append(ch_)
            top = sorted(ch_.items(), key=lambda kv: -abs(kv[1]))[:3]
            irows.append(dict(intervention=name, metric=METRICS[l], dJ=dJ,
                              completeness=abs(sum(ch_.values()) - dJ) / max(abs(d0["J"]), 1e-300),
                              top_changes="; ".join(f"{k}{'(' + alias.get(k) + ')' if alias.get(k) else ''}:{v:+.3g}" for k, v in top)))
    chosen, cov = hm.adaptive_dictionary(items, eps=0.05)
    return mdf, pd.DataFrame(irows), chosen, cov
