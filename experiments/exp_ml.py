"""Machine-learning evaluation of KinetiMotif features (graph-level tasks) with
leakage-free pipelines (selection, scaling and imputation inside the folds)."""
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from envirokinetish import features
from envirokinetish import kinetics as kn
from envirokinetish import paradox


class ReliefF(BaseEstimator, TransformerMixin):
    """Compact ReliefF re-implementation (Kononenko 1994), not the authors' code."""

    def __init__(self, k=64, n_neighbors=10, n_samples=300, random_state=0):
        self.k, self.n_neighbors, self.n_samples, self.random_state = k, n_neighbors, n_samples, random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, float)
        rngs = X.max(0) - X.min(0); rngs[rngs == 0] = 1
        Xs = (X - X.min(0)) / rngs
        w = np.zeros(X.shape[1])
        idx = rng.choice(len(X), min(self.n_samples, len(X)), replace=False)
        for i in idx:
            dist = np.abs(Xs - Xs[i]).sum(1); dist[i] = np.inf
            same = np.where(y == y[i])[0]; diff = np.where(y != y[i])[0]
            hits = same[np.argsort(dist[same])[: self.n_neighbors]]
            miss = diff[np.argsort(dist[diff])[: self.n_neighbors]]
            w += np.abs(Xs[miss] - Xs[i]).mean(0) - np.abs(Xs[hits] - Xs[i]).mean(0)
        self.scores_ = w
        self.idx_ = np.argsort(-w)[: self.k]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.idx_]


def basic_and_centrality(K, d, m0):
    n = K.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i, j in zip(*np.nonzero(K)):
        G.add_edge(int(i), int(j), weight=K[i, j])
    m = G.number_of_edges()
    rec = sum(1 for i, j in G.edges if G.has_edge(j, i)) / max(m, 1)
    basic = [n, m, m / (n * (n - 1)), np.log10(K[K > 0]).mean(), np.mean(d > 0),
             np.log10(d[d > 0]).mean(), rec, int(np.argmax(m0) in [v for v in G if G.out_degree(v) == 0])]
    A = kn.state_matrix(K, d)
    h = -np.diag(A); Q = (A + np.diag(h)) / h[None, :]
    N = np.linalg.inv(np.eye(n) - Q)
    z = kn.resolvent(A) @ m0
    Tthr = z * h
    fci = float(np.sum((np.diag(N) - 1) / np.diag(N) * Tthr) / Tthr.sum())
    deg = np.array([G.degree(v) for v in G])
    pr = np.array(list(nx.pagerank(G, weight="weight").values()))
    bt = np.array(list(nx.betweenness_centrality(G).values()))
    src = int(np.argmax(m0))
    cent = [deg.mean(), deg.max(), deg[src], pr.max(), pr[src], bt.max(), bt[src], fci]
    return np.array(basic, float), np.array(cent, float)


def labels(K, d, A, m0, rec):
    n = K.shape[0]
    R = kn.resolvent(A); z = R @ m0
    W = np.c_[np.ones(n), np.eye(n)[rec]]
    J = W.T @ z
    p1 = p3 = False
    for i, j in kn.edge_list(K):
        K2 = K.copy(); K2[i, j] *= 2
        z2 = kn.resolvent(kn.state_matrix(K2, d)) @ m0
        if z2.sum() < z.sum() * (1 - 1e-10) and np.any(z2 > z * (1 + 1e-9) + 1e-15):
            p1 = True
        dJ = W.T @ z2 - J
        if dJ.min() < -1e-9 * J.max() and dJ.max() > 1e-9 * J.max():
            p3 = True
    return int(p1), int(p3)


def make_dataset(n_graphs, seed, out):
    rng = np.random.default_rng(seed)
    X, Y, B, C, meta = [], [], [], [], []
    t = np.linspace(0, 1, 2)
    for g in range(n_graphs):
        n = int(rng.integers(3, 8))
        K, d, A = paradox.random_model(rng, n, rng.uniform(0.2, 0.7), rate_scale=(-2, 0.5),
                                        removal_frac=rng.uniform(0.2, 0.9), reciprocity=rng.uniform(0, 0.8))
        src = int(rng.integers(n)); m0 = np.zeros(n); m0[src] = 1
        z0 = kn.resolvent(A) @ m0
        cand = [v for v in range(n) if v != src and z0[v] > 0]
        rec = int(rng.choice(cand)) if cand else src
        w = np.eye(n)[rec]                       # receptor-exposure risk in a reachable compartment
        lam = -kn.spectral_abscissa(A)
        tg = np.linspace(0, 10 / lam, 40)
        sensors = sorted(rng.choice(n, max(1, n // 3), replace=False).tolist())
        f, mask, _ = features.extract(K, d, m0, w, tg, sensors=sensors, inputs=[src],
                                      hidden=np.array([v not in sensors for v in range(n)]))
        b, c = basic_and_centrality(K, d, m0)
        X.append(f); B.append(b); C.append(c); Y.append(labels(K, d, A, m0, rec)); meta.append((n, src))
    X = np.array(X); Y = np.array(Y); B = np.array(B); C = np.array(C)
    np.savez_compressed(f"{out}/exp_ml_dataset.npz", X=X, Y=Y, B=B, C=C)
    return X, Y, B, C


def feature_sets(X, B, C):
    names = features.names()
    mot = np.array([nm.split("_")[0] for nm in names[:512]])
    core = X[:, :512]
    sel = lambda lo, hi: core[:, [k for k, m in enumerate(mot) if lo <= int(m[1:]) <= hi]]
    return {
        "Basic graph statistics": B,
        "Centrality + Finn cycling index": np.c_[B, C],
        "Dyads only (M01-M02)": np.c_[B, sel(1, 2)],
        "Triads only (M03-M15)": np.c_[B, sel(3, 15)],
        "Tetrads only (M16-M32)": np.c_[B, sel(16, 32)],
        "KinetiMotif-32 core (512)": np.c_[B, core],
        "KinetiMotif extended (1008)": np.c_[B, X],
    }


def pipe(model, k=None, selector="anova"):
    steps = [("imp", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)),
             ("var", VarianceThreshold(0.0)), ("sc", StandardScaler())]
    if k is not None:
        if selector == "anova":
            steps.append(("sel", SelectKBest(f_classif, k=k)))
        elif selector == "mi":
            steps.append(("sel", SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=0), k=k)))
        else:
            steps.append(("sel", ReliefF(k=k)))
    steps.append(("clf", model))
    return Pipeline(steps)


MODELS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=2000, C=0.5),
    "kNN (tuned k)": lambda: GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [3, 7, 15]}, cv=3, scoring="balanced_accuracy"),
    "SVM (RBF, tuned C)": lambda: GridSearchCV(SVC(probability=True), {"C": [0.5, 4]}, cv=3, scoring="balanced_accuracy"),
    "Random forest": lambda: RandomForestClassifier(300, random_state=0, n_jobs=1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
    "Decision tree (depth 4)": lambda: DecisionTreeClassifier(max_depth=4, random_state=0),
}


def nadeau_bengio(a, b, n_train, n_test):
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    tstat = d.mean() / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.t.sf(abs(tstat), J - 1)
    return float(d.mean()), float(tstat), float(p)


def evaluate(X, Y, B, C, out, seed=0):
    sets = feature_sets(X, B, C)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    rows = []
    for ti, task in enumerate(["P1-prone", "P3-prone"]):
        y = Y[:, ti]
        for sname, F in sets.items():
            k = 64 if F.shape[1] > 100 else None
            for mname in (MODELS if sname in ("KinetiMotif extended (1008)", "Centrality + Finn cycling index", "KinetiMotif-32 core (512)")
                          else ["Random forest", "Logistic regression"]):
                for fold, (tr, te) in enumerate(cv.split(F, y)):
                    t0 = time.time()
                    p = pipe(MODELS[mname](), k=k)
                    p.fit(F[tr], y[tr])
                    pr = p.predict(F[te]); sc = p.predict_proba(F[te])[:, 1]
                    rows.append({"task": task, "features": sname, "model": mname, "fold": fold,
                                 "bal_acc": balanced_accuracy_score(y[te], pr), "MCC": matthews_corrcoef(y[te], pr),
                                 "F1": f1_score(y[te], pr), "AUROC": roc_auc_score(y[te], sc),
                                 "seconds": time.time() - t0, "n_train": len(tr), "n_test": len(te)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_ml_folds.csv", index=False)
    summ = df.groupby(["task", "features", "model"])[["bal_acc", "MCC", "F1", "AUROC"]].agg(["mean", "std"])
    summ.to_csv(f"{out}/exp_ml_summary.csv")
    # paired corrected tests: extended RF vs every other feature set with RF; Holm correction
    tests = []
    for task in df.task.unique():
        ref = df[(df.task == task) & (df.features == "KinetiMotif extended (1008)") & (df.model == "Random forest")].sort_values("fold")
        for sname in sets:
            if sname == "KinetiMotif extended (1008)":
                continue
            oth = df[(df.task == task) & (df.features == sname) & (df.model == "Random forest")].sort_values("fold")
            md, ts, p = nadeau_bengio(ref.AUROC.values, oth.AUROC.values, ref.n_train.iloc[0], ref.n_test.iloc[0])
            tests.append({"task": task, "comparison": f"extended vs {sname}", "mean_diff_AUROC": md, "t": ts, "p": p})
    tdf = pd.DataFrame(tests)
    for task in tdf.task.unique():
        m = tdf.task == task
        order = np.argsort(tdf[m].p.values)
        holm = np.empty(len(order)); holm[order] = np.minimum(np.maximum.accumulate((len(order) - np.arange(len(order))) * tdf[m].p.values[order]), 1)
        tdf.loc[m, "p_holm"] = holm
    tdf.to_csv(f"{out}/exp_ml_tests.csv", index=False)
    # permutation importance of the extended RF on a held-out split (task P1)
    y = Y[:, 0]
    F = sets["KinetiMotif extended (1008)"]
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=1).split(F, y))
    p = pipe(RandomForestClassifier(300, random_state=0), k=64).fit(F[tr], y[tr])
    pi = permutation_importance(p, F[te], y[te], n_repeats=10, random_state=0, scoring="roc_auc")
    fn = ["n", "m", "density", "mean_log_rate", "frac_removing", "mean_log_removal", "reciprocity", "source_is_sink"] + features.names()
    imp = pd.DataFrame({"feature": fn, "importance": pi.importances_mean, "sd": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(f"{out}/exp_ml_permutation_importance.csv", index=False)
    # ReliefF vs mutual information selector (RF, extended, task P1)
    rel = []
    for selector in ("anova", "mi", "relieff"):
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2).split(F, y)):
            p = pipe(RandomForestClassifier(300, random_state=0), k=64, selector=selector).fit(F[tr], y[tr])
            rel.append({"selector": selector, "fold": fold, "AUROC": roc_auc_score(y[te], p.predict_proba(F[te])[:, 1]),
                        "bal_acc": balanced_accuracy_score(y[te], p.predict(F[te]))})
    pd.DataFrame(rel).to_csv(f"{out}/exp_ml_selectors.csv", index=False)
    return df, summ, tdf, imp, pd.DataFrame(rel)
