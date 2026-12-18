"""Experiment P: independent ML validation with KinetiMotif-119 + HyperMotif
features, INCA / CWINCA selection, an analytic potential-geometry rule, and
external validation under generator shift.

Training distribution A: paradox.random_model, n = 3-7 (as in v1.0).
External test distributions (never seen in training or selection):
  B1 size shift      : same generator, n = 8-12
  B2 topology shift  : small watershed networks (2-3 reaches, n = 10-15)
  B3 rate shift      : n = 3-7, rates log-uniform over 10^-3..10^1.5, sparse removal
Labels (as v1.0): P1-prone, P3-prone under doubling of any existing transfer."""
import time

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from envirokinetish import hypermotif as hm, kinetics as kn, largegraph as lg, paradox
from envirokinetish.inca import CWINCA, INCA
from exp_ml import basic_and_centrality, labels

KM_IDS = None


def km_ids():
    global KM_IDS
    if KM_IDS is None:
        KM_IDS = sorted(v["id"] for v in hm.km119_index().values())
    return KM_IDS


def analytic_rule(K, d, A, m0, rec, tol=0.0):
    """First-order potential-geometry sign rule for both labels (no learning).

    tol = 0 reproduces the sign-only rule of the original submission. tol > 0 ignores
    potential differences below tol times the largest potential of the same metric
    (the manuscript uses tol = 1e-12; any value from 2e-13 to 1e-9 gives the same counts).
    The rule does not apply the finite-effect thresholds of the reference labels."""
    n = K.shape[0]
    R = kn.resolvent(A); z = R @ m0
    W = np.c_[np.ones(n), np.eye(n)[rec]]
    P = R.T @ W
    s0 = np.abs(P[:, 0]).max() if tol > 0 else 1.0
    s1 = np.abs(P[:, 1]).max() if tol > 0 else 1.0
    p1 = p3 = 0.0
    for i, j in kn.edge_list(K):
        g = P[j] - P[i]
        if z[i] <= 0:
            continue
        a, b = g[0] / s0, g[1] / s1
        u = R[:, j] - R[:, i]                      # first-order change direction of z
        if a < -tol and np.any(u * z[i] > 1e-12 * z.max()):
            p1 = 1.0
        if (a < -tol and b > tol) or (b < -tol and a > tol):
            p3 = 1.0
    return p1, p3


def exact_rule(K, d, A, m0, rec):
    """Exact finite-change labels by the rank-one (Sherman-Morrison) update, with the
    same thresholds as exp_ml.labels; no refactorization and no training."""
    n = K.shape[0]
    R = kn.resolvent(A); z = R @ m0
    W = np.c_[np.ones(n), np.eye(n)[rec]]; J = W.T @ z
    p1 = p3 = 0
    for i, j in kn.edge_list(K):
        delta = K[i, j]                             # doubling adds delta = k_ij
        u = np.zeros(n); u[j] += 1; u[i] -= 1
        den = 1.0 - delta * (R[i] @ u)             # 1 - delta (R_ij - R_ii)
        dz = delta * z[i] * (R @ u) / den
        z2 = z + dz
        if z2.sum() < z.sum() * (1 - 1e-10) and np.any(z2 > z * (1 + 1e-9) + 1e-15):
            p1 = 1
        dJ = W.T @ dz
        if dJ.min() < -1e-9 * J.max() and dJ.max() > 1e-9 * J.max():
            p3 = 1
    return p1, p3


def graph_features(K, d, m0, rec):
    n = K.shape[0]
    A = kn.state_matrix(K, d)
    b, c = basic_and_centrality(K, d, m0)
    feats = []
    for w in (np.ones(n), np.eye(n)[rec]):
        dec = hm.decompose_km119(A, m0, w)
        J = dec["J"] if dec["J"] > 0 else np.nan
        v = [dec["classes"].get(k, 0.0) / J for k in km_ids()] + [dec["monad"] / J, dec["big"] / J]
        H = hm.hypermotif(A, m0, w, dec)
        lens = np.zeros(6); cyc = np.zeros(4)
        for sig, val in H["signatures"].items():
            nscc = int(sig.split("[")[1].split(" ")[0].rstrip("+")); ncy = int(sig.split("|")[1].split(" ")[0].rstrip("+"))
            lens[min(nscc, 6) - 1] += val / J; cyc[min(ncy, 3)] += val / J
        feats += v + lens.tolist() + cyc.tolist()
    # potential-geometry descriptors
    R = kn.resolvent(A); W = np.c_[np.ones(n), np.eye(n)[rec]]; P = R.T @ W
    E = kn.edge_list(K)
    g = np.array([P[j] - P[i] for i, j in E])
    geo = [np.mean(g[:, 0] > 0), np.mean(g[:, 1] > 0), np.mean(np.sign(g[:, 0]) != np.sign(g[:, 1])),
           np.std(np.log(P[:, 0] + 1e-300)), np.corrcoef(P[:, 0], P[:, 1])[0, 1] if np.std(P[:, 1]) > 0 else 0.0]
    return b, c, np.array(feats, float), np.array(geo, float)


def gen(kind, rng):
    if kind == "A":
        n = int(rng.integers(3, 8))
        return paradox.random_model(rng, n, rng.uniform(0.2, 0.7), rate_scale=(-2, 0.5),
                                    removal_frac=rng.uniform(0.2, 0.9), reciprocity=rng.uniform(0, 0.8))[:2]
    if kind == "B1":
        n = int(rng.integers(8, 13))
        return paradox.random_model(rng, n, rng.uniform(0.15, 0.5), rate_scale=(-2, 0.5),
                                    removal_frac=rng.uniform(0.2, 0.9), reciprocity=rng.uniform(0, 0.8))[:2]
    if kind == "B2":
        M, _ = lg.watershed(int(rng.integers(2, 4)), rng)
        K = np.zeros((M.n, M.n)); K[M.src, M.dst] = M.k
        return K, M.d.copy()
    if kind == "B3":
        n = int(rng.integers(3, 8))
        return paradox.random_model(rng, n, rng.uniform(0.2, 0.7), rate_scale=(-3, 1.5),
                                    removal_frac=rng.uniform(0.1, 0.3), reciprocity=rng.uniform(0, 0.8))[:2]


def make(kind, n_graphs, seed):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n_graphs:
        K, d = gen(kind, rng)
        n = K.shape[0]
        A = kn.state_matrix(K, d)
        src = int(rng.integers(n)); m0 = np.eye(n)[src]
        z0 = kn.resolvent(A) @ m0
        cand = [v for v in range(n) if v != src and z0[v] > 1e-12 * z0.max()]
        if not cand:
            continue
        rec = int(rng.choice(cand))
        y = labels(K, d, A, m0, rec)
        rule = analytic_rule(K, d, A, m0, rec)
        b, c, f, geo = graph_features(K, d, m0, rec)
        rows.append((b, c, f, geo, y, rule))
    B = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); F = np.array([r[2] for r in rows])
    G = np.array([r[3] for r in rows]); Y = np.array([r[4] for r in rows]); RU = np.array([r[5] for r in rows])
    return dict(B=B, C=C, F=F, G=G, Y=Y, RU=RU)


def sets(D):
    return {"Basic graph statistics": D["B"], "Centrality + Finn cycling index": np.c_[D["B"], D["C"]],
            "KinetiMotif-119 + HyperMotif": np.c_[D["B"], D["F"]],
            "KM-119 + HyperMotif + potential geometry": np.c_[D["B"], D["F"], D["G"]]}


def models():
    return {"RF": lambda: RandomForestClassifier(400, min_samples_leaf=2, n_jobs=2, random_state=0),
            "Logistic": lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))}


def evaluate(DA, ext, seed=0):
    rows = []
    for t, task in enumerate(["P1-prone", "P3-prone"]):
        y = DA["Y"][:, t]
        rows.append(dict(task=task, features="Analytic potential-geometry rule (no training)", model="rule", selector="-",
                         cv_auroc=roc_auc_score(y, DA["RU"][:, t]),
                         **{f"ext_{k}": roc_auc_score(D["Y"][:, t], D["RU"][:, t]) if len(set(D["Y"][:, t])) > 1 else np.nan for k, D in ext.items()}))
        SA = sets(DA); SE = {k: sets(D) for k, D in ext.items()}
        for fs, X in SA.items():
            X = np.nan_to_num(X)
            for mname, mk in models().items():
                for sel in ["none", "INCA", "CWINCA"]:
                    if sel != "none" and not fs.startswith("KinetiMotif"):
                        continue
                    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
                    aucs = []
                    for tr, te in skf.split(X, y):
                        cols = np.arange(X.shape[1])
                        if sel != "none":
                            s = (INCA if sel == "INCA" else CWINCA)(seed=seed, cv=3).fit(X[tr], y[tr]); cols = s.support_
                        m = mk().fit(X[tr][:, cols], y[tr])
                        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te][:, cols])[:, 1]))
                    cols = np.arange(X.shape[1]); nsel = X.shape[1]
                    if sel != "none":
                        s = (INCA if sel == "INCA" else CWINCA)(seed=seed, cv=3).fit(X, y); cols = s.support_; nsel = len(cols)
                    m = mk().fit(X[:, cols], y)
                    ext_auc = {}
                    for k, S in SE.items():
                        ye = ext[k]["Y"][:, t]
                        Xe = np.nan_to_num(S[fs])
                        ext_auc[f"ext_{k}"] = roc_auc_score(ye, m.predict_proba(Xe[:, cols])[:, 1]) if len(set(ye)) > 1 else np.nan
                    rows.append(dict(task=task, features=fs, model=mname, selector=sel, n_features=nsel,
                                     cv_auroc=float(np.mean(aucs)), cv_sd=float(np.std(aucs)), **ext_auc))
    return pd.DataFrame(rows)
