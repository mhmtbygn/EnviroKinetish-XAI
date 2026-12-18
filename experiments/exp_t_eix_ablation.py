"""Experiment T: EIX seven-question answers, physical consistency of
attributions, adaptive-dictionary stability, and the ablation of the robust
certificate (sampling only versus exact robust potentials)."""
import numpy as np
import pandas as pd

from envirokinetish import eix, fuzzy, hypermotif as hm, kinetics as kn, paradox


def t1_eix_answers():
    from exp_ghi_connectome import build, NODES, INTERVENTIONS, METRICS, to_changes
    K, d, W, m0, ix, layer = build()
    rows = []
    for name, spec in INTERVENTIONS.items():
        ch, rm, _ = to_changes(spec, K, d, ix)
        rep = eix.explain(K, d, m0, W, ch, removal=rm, names=NODES, metric_names=METRICS)
        a = eix.answers(rep, top=2)
        hm_ = a["how much"]
        top_edge = a["why"]["Surface-water exposure"][0]
        key = top_edge[0]
        edge = f"removal {NODES[key[1]]}" if key[0] == "d" else f"{NODES[key[0]]}->{NODES[key[1]]}"
        media = a["which media"]["Surface-water exposure"]
        mot = a["which motifs"]["Surface-water exposure"]
        sinks = a["removed or moved"]["sink_share_change"]
        rows.append(dict(intervention=name,
                         **{f"dJ% {k}": 100 * v[1] for k, v in hm_.items()},
                         verdict=a["verdict"],
                         main_cause_SW=f"{edge} ({top_edge[1]:+.3g})",
                         media_SW="; ".join(f"{m} {v:+.3g}" for m, v in media),
                         motif_SW="; ".join(f"{k} {v:+.3g}" for k, v in mot),
                         sink_change="; ".join(f"{m} {100 * v:+.1f} pp" for m, v in sinks),
                         burden_up=", ".join(a["removed or moved"]["compartments_with_higher_burden"]) or "none",
                         completeness=a["verifiable"]["attribution completeness (max rel.)"],
                         motif_completeness=a["verifiable"]["motif completeness (max rel.)"],
                         fate_mass_balance=a["verifiable"]["mass balance of fate"]))
    return pd.DataFrame(rows)


def t2_physical_consistency(n=1000, seed=41):
    """Multi-change interventions: does the sign of each change's forward
    attribution equal sign(delta)*sign(P'_j - P'_i)... (by theory, forward
    attribution of change e is delta_e (P_j - P_i) z'_i: sign fixed by baseline
    potentials).  Also: removal attributions never positive."""
    rng = np.random.default_rng(seed)
    agree = tot = rem_bad = rem_tot = 0
    for _ in range(n):
        m = int(rng.integers(5, 12))
        K, d, A = paradox.random_model(rng, m, rng.uniform(0.2, 0.6))
        E = kn.edge_list(K)
        pick = rng.choice(len(E), min(3, len(E)), replace=False)
        ch = [(E[q][0], E[q][1], float(rng.choice([-0.5, 1.0])) * K[E[q]]) for q in pick]
        rm = [(int(rng.integers(m)), 0.05)]
        m0 = rng.random(m); w = rng.random(m)
        try:
            Ap = kn.state_matrix(*eix.apply_changes(K, d, ch, rm)[:2])
        except ValueError:
            continue
        if not kn.is_stable(Ap):
            continue
        att = kn.exact_attribution(A, Ap, m0, w, ch, rm, scheme="forward")
        P = kn.resolvent(A).T @ w
        for (i, j, de) in ch:
            v = att[(i, j)]
            if abs(v) < 1e-12:
                continue
            tot += 1; agree += int(np.sign(v) == np.sign(de * (P[j] - P[i])))
        for (i, dd) in rm:
            rem_tot += 1; rem_bad += int(att[("d", i)] > 1e-12)
    return dict(edge_attributions=tot, sign_matches_potential_difference=agree, removal_attributions=rem_tot, removal_positive=rem_bad)


def t3_adaptive_stability(seed=5, B=200):
    from exp_ghi_connectome import build, INTERVENTIONS, METRICS, to_changes
    import make_figures_v11 as MF
    items = MF._items_cache()
    full, cov = hm.adaptive_dictionary(items, eps=0.05)
    rng = np.random.default_rng(seed)
    jac, oob_cov, sizes = [], [], []
    keys_all = sorted({k for d_ in items for k in d_})
    for _ in range(B):
        idx = rng.choice(len(items), len(items), replace=True)
        oob = [i for i in range(len(items)) if i not in set(idx)]
        ch, _ = hm.adaptive_dictionary([items[i] for i in idx], eps=0.05)
        sizes.append(len(ch))
        jac.append(len(set(ch) & set(full)) / len(set(ch) | set(full)))
        if oob:
            X = np.array([[abs(items[i].get(k, 0.0)) for k in keys_all] for i in oob])
            X = X / np.maximum(X.sum(1, keepdims=True), 1e-300)
            oob_cov.append(X[:, [keys_all.index(k) for k in ch]].sum(1).mean())
    # random graphs: two independent halves of the 2,000-graph ranking
    l1 = pd.read_csv("results/tables_v11/exp_l1_km119_random.csv") if False else None
    return dict(full_size=len(full), full_coverage=cov, boot_size_median=float(np.median(sizes)),
                boot_size_IQR=f"{np.percentile(sizes, 25):.0f}-{np.percentile(sizes, 75):.0f}",
                jaccard_median=float(np.median(jac)), jaccard_IQR=f"{np.percentile(jac, 25):.2f}-{np.percentile(jac, 75):.2f}",
                oob_coverage_median=float(np.median(oob_cov)), oob_coverage_p05=float(np.percentile(oob_cov, 5)))


def t3b_random_halves(n_graphs=2000, seed=21):
    """Rank stability of class shares across two disjoint halves of random graphs."""
    rng = np.random.default_rng(seed)
    shares = []
    for g in range(n_graphs):
        n = int(rng.integers(4, 11))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.15, 0.6))
        src = int(rng.integers(n)); m0 = np.eye(n)[src]
        z = kn.resolvent(A) @ m0
        cand = [v for v in range(n) if v != src and z[v] > 1e-12 * z.max()]
        rec = int(rng.choice(cand)) if cand else src
        dec = hm.decompose_km119(A, m0, np.eye(n)[rec]); H = hm.hypermotif(A, m0, np.eye(n)[rec], dec)
        s = {k: v / dec["J"] for k, v in dec["classes"].items()}; s.update({k: v / dec["J"] for k, v in H["signatures"].items()})
        s["monad"] = dec["monad"] / dec["J"]
        shares.append(s)
    keys = sorted({k for s in shares for k in s})
    X = np.array([[s.get(k, 0.0) for k in keys] for s in shares])
    perm = rng.permutation(n_graphs); a, b = X[perm[: n_graphs // 2]].mean(0), X[perm[n_graphs // 2:]].mean(0)
    from scipy.stats import spearmanr
    def topset(v, eps=0.05):
        o = np.argsort(-v); c = np.cumsum(v[o]) / v.sum(); return set(o[: int(np.searchsorted(c, 1 - eps) + 1)])
    ta, tb = topset(a), topset(b)
    return dict(classes=len(keys), spearman_halves=float(spearmanr(a, b)[0]), top95_size_a=len(ta), top95_size_b=len(tb),
                top95_jaccard=len(ta & tb) / len(ta | tb))


def t4_certificate_ablation(n_samples=150, seed=7):
    """Sampling-only sign claims versus exact robust potentials on every box."""
    from exp_ghi_connectome import build, NODES
    from exp_n_fuzzy import FOOTPRINTS
    K, d, W, m0, ix, layer = build(); n = len(NODES); E = kn.edge_list(K)
    rng = np.random.default_rng(seed); rows = []
    for fp, (su_k, sl_k, su_d, sl_d) in FOOTPRINTS.items():
        fK = {(i, j): fuzzy.IT2TFN(K[i, j], su_k, sl_k) for i, j in E}
        fd = {i: fuzzy.IT2TFN(d[i], su_d, sl_d) for i in range(n) if d[i] > 0}
        for which, alpha in (("umf", 0.0), ("umf", 0.5), ("lmf", 0.75)):
            box = fuzzy.alpha_box(K, d, fK, fd, alpha, which)
            Kl, Kh, dl, dh = box
            samp = []
            for _ in range(n_samples):
                Kp = Kl + rng.random(K.shape) * (Kh - Kl); dp = dl + rng.random(n) * (dh - dl)
                samp.append(kn.risk_potential(kn.state_matrix(Kp, dp), W))
            samp = np.array(samp)
            signs, stats, _ = fuzzy.sign_certify(*box, W, E, rng=np.random.default_rng(seed), max_split=48)
            claim = wrong = indef = unres = 0
            for (i, j) in E:
                for l in range(W.shape[1]):
                    g = samp[:, j, l] - samp[:, i, l]
                    if g.min() > 0 or g.max() < 0:
                        claim += 1
                        ex = signs[(i, j)][l]
                        want = "harmful" if g.min() > 0 else "safe"
                        wrong += int(ex not in (want,)); indef += int(ex == "indefinite" or ex == ("safe" if want == "harmful" else "harmful")); unres += int(ex == "unresolved")
            rows.append(dict(footprint=fp, membership=which, alpha=alpha, sampling_definite_claims=claim,
                             not_confirmed_by_exact=wrong, shown_wrong_by_exact=indef, left_unresolved=unres,
                             share_shown_wrong=indef / max(claim, 1)))
    return pd.DataFrame(rows)
