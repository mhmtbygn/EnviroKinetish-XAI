"""Experiment A: KinetiMotif-32 validation, complete <=4-node library, walk-support
realizability and motif-level kinetic behaviour on standardized rate settings."""
import os

import numpy as np
import pandas as pd

from envirokinetish import decomposition as dc
from envirokinetish import kinetics as kn
from envirokinetish import motifs as mt


def motif_kinetics(n, edges, k=1.0, d_sink=0.1, d_all=0.01):
    """Standardized kinetic realization: all edges rate k, every node removal d_all,
    sinks (no out-edge) removal d_sink; pulse in node 0; total-persistence risk."""
    K = np.zeros((n, n))
    for a, b in edges:
        K[a, b] = k
    d = np.full(n, d_all)
    for v in range(n):
        if K[v].sum() == 0:
            d[v] = d_sink
    A = kn.state_matrix(K, d)
    R = kn.resolvent(A)
    best = None
    for s in range(n):  # report the source that maximizes persistence
        m0 = np.zeros(n); m0[s] = 1
        T = float(np.ones(n) @ R @ m0)
        if best is None or T > best[1]:
            best = (s, T)
    s, T = best
    m0 = np.zeros(n); m0[s] = 1
    B, h = kn.decompose(A)
    Q = B / h[None, :]
    Nn = np.linalg.inv(np.eye(n) - Q)
    ret = 1 - 1 / np.diag(Nn)
    S, E = kn.edge_sensitivity(A, m0, np.ones(n))
    D = dc.motif_decomposition(A, m0, np.ones(n))
    return {"source": s, "persistence": T, "max_return_prob": float(ret.max()),
            "amplification": float(np.diag(Nn).max()),
            "frac_edges_harmful": float(np.mean(S[:, 0] > 0)) if len(E) else np.nan,
            "self_share": D["motif"].get(mt.CANON_TO_MOTIF.get(mt.canonical(edges, n), ["?"])[0], 0.0) / D["J"]}


def run(out):
    os.makedirs(out, exist_ok=True)
    tri = mt.validate_triads()
    rows = []
    for mid, (name, n, e) in mt.MOTIFS.items():
        inv = mt.invariants(e, n)
        kin = motif_kinetics(n, e)
        rows.append({"motif": mid, "name": name, "edges": str(e), "nx_triad": tri.get(mid, ("", ""))[1],
                     "canonical_code": mt.canonical(e, n)[1], "physical": mt.PHYSICAL[mid], **inv, **kin,
                     "realizable_condensation": mt.walk_realizable_condensation(e, n)})
    dfm = pd.DataFrame(rows)
    dfm.to_csv(f"{out}/kinetimotif32_dictionary.csv", index=False)
    lib = mt.library()
    lrows = []
    for r in lib:
        e, n = r["edges"], r["n"]
        inv = mt.invariants(e, n)
        kin = motif_kinetics(n, e)
        lrows.append({"n": n, "code": r["code"][1], "edges": str(e), "dictionary": r["motif"] or "", **inv, **kin})
    dfl = pd.DataFrame(lrows)
    dfl.to_csv(f"{out}/complete_library_214.csv", index=False)
    summary = {
        "dictionary_size": len(mt.MOTIFS), "duplicates": len(mt.duplicates()),
        "triad_labels_match": all(a == b for a, b in tri.values()),
        "n_classes_2": int((dfl.n == 2).sum()), "n_classes_3": int((dfl.n == 3).sum()),
        "n_classes_4": int((dfl.n == 4).sum()),
        "dict_realizable": int(dfm.walk_realizable.sum()),
        "dict_unrealizable": ",".join(dfm.motif[~dfm.walk_realizable]),
        "lib4_realizable": int(dfl[(dfl.n == 4)].walk_realizable.sum()),
        "lib3_realizable": int(dfl[(dfl.n == 3)].walk_realizable.sum()),
        "criterion_agrees": bool((dfm.walk_realizable == dfm.realizable_condensation).all()),
    }
    # tetrads that are walk-realizable but outside the dictionary, ranked by persistence
    miss = dfl[(dfl.n == 4) & dfl.walk_realizable & (dfl.dictionary == "")].sort_values("persistence", ascending=False)
    miss.to_csv(f"{out}/realizable_tetrads_outside_dictionary.csv", index=False)
    summary["lib4_realizable_outside_dict"] = len(miss)
    pd.Series(summary).to_csv(f"{out}/exp_a_summary.csv")
    return dfm, dfl, summary
