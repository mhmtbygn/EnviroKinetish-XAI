"""Experiment N: tightened IT2 fuzzy certificates on the illustrative connectome.

Compares, footprint by footprint and alpha-cut by alpha-cut:
  v1.0  M-matrix inverse-isotone outer enclosure (fails when the relaxed lower
        matrix is singular) + sampled inner range;
  v1.1  exact componentwise potential ranges (robust policy iteration; attained)
        + bisection certification + witnesses of both signs."""
import time

import numpy as np
import pandas as pd

from envirokinetish import fuzzy, kinetics as kn

FOOTPRINTS = {"narrow": (0.3, 0.15, 0.3, 0.15), "wide": (0.6, 0.3, 0.6, 0.3), "very wide": (0.85, 0.5, 0.85, 0.5)}


def run(alphas=(0.0, 0.25, 0.5, 0.75), seed=7, max_split=48):
    from exp_ghi_connectome import build, NODES
    K, d, W, m0, ix, layer = build()
    n = len(NODES); E = kn.edge_list(K)
    rng = np.random.default_rng(seed)
    rows = []; edge_rows = []
    for fp, (su_k, sl_k, su_d, sl_d) in FOOTPRINTS.items():
        fK = {(i, j): fuzzy.IT2TFN(K[i, j], su_k, sl_k) for i, j in E}
        fd = {i: fuzzy.IT2TFN(d[i], su_d, sl_d) for i in range(n) if d[i] > 0}
        for which in ("umf", "lmf"):
            for alpha in alphas:
                box = fuzzy.alpha_box(K, d, fK, fd, alpha, which)
                if which == "lmf" and alpha > 0.8:
                    continue
                t0 = time.perf_counter()
                ob = fuzzy.outer_bounds(*box, W)
                t_old = time.perf_counter() - t0
                if ob is not None:
                    old = fuzzy.classify(ob["g_lo"], ob["g_hi"], E)
                    cnt_old = pd.Series(list(old.values())).value_counts().to_dict()
                else:
                    cnt_old = {"enclosure failed": len(E)}
                t0 = time.perf_counter()
                try:
                    signs, stats, (plo, phi) = fuzzy.sign_certify(*box, W, E, rng=rng, max_split=max_split)
                    new = {e: fuzzy.robust_class(s) for e, s in signs.items()}
                    cnt_new = pd.Series(list(new.values())).value_counts().to_dict()
                    ok_new = True
                except ValueError as err:
                    cnt_new = {"non-Hurwitz vertex": len(E)}; stats = {}; ok_new = False; new = {}
                t_new = time.perf_counter() - t0
                # tightness: compare exact potential widths with v1.0 enclosure widths
                if ob is not None and ok_new:
                    wr = float(np.nanmedian((ob["P_hi"] - ob["P_lo"]) / np.maximum(phi - plo, 1e-300)))
                else:
                    wr = np.nan
                row = dict(footprint=fp, membership=which, alpha=alpha, time_old_s=t_old, time_new_s=t_new,
                           width_ratio_old_over_exact=wr, **{f"old:{k}": v for k, v in cnt_old.items()},
                           **{f"new:{k}": v for k, v in cnt_new.items()}, **{f"stat:{k}": v for k, v in stats.items()})
                rows.append(row)
                if fp == "wide" and which == "umf" and alpha == 0.0 and ok_new:
                    for (i, j), s in signs.items():
                        edge_rows.append(dict(edge=f"{NODES[i]}->{NODES[j]}", cls=new[(i, j)], per_metric=",".join(s)))
    return pd.DataFrame(rows).fillna(0), pd.DataFrame(edge_rows)
