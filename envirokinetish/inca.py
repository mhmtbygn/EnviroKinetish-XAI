"""Feature selection by Neighbourhood Component Analysis weights:
INCA (iterative NCA, Tuncer et al.) and CWINCA (cumulative-weight INCA).

Clearly labelled re-implementations for this study:
  * NCA feature weights follow Yang, Wang and Zuo (2012): maximise the
    leave-one-out stochastic nearest-neighbour accuracy with per-feature
    weights w_l^2 in the distance, minus lambda * ||w||^2, by gradient ascent.
  * INCA: sort features by NCA weight; evaluate the top-k subsets for k in a
    range with an inner cross-validated classifier; select the best k.
  * CWINCA: normalise the NCA weights, keep the smallest set whose cumulative
    weight exceeds a threshold, iterating the threshold over a grid and choosing
    the best by inner cross-validation.
All selection is done inside the training folds only (no leakage)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ["nca_weights", "INCA", "CWINCA"]


def nca_weights(X, y, lam=1.0, sigma=1.0, n_iter=60, lr=0.5, max_n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float); y = np.asarray(y)
    if len(X) > max_n:
        idx = rng.choice(len(X), max_n, replace=False); X, y = X[idx], y[idx]
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    X = (X - mu) / sd
    n, p = X.shape
    w = np.ones(p)
    same = (y[:, None] == y[None, :]).astype(float)
    for it in range(n_iter):
        D = np.zeros((n, n))
        w2 = w ** 2
        for l in range(p):
            D += w2[l] * np.abs(X[:, l][:, None] - X[:, l][None, :])
        K = np.exp(-(D - D.min(1, keepdims=True)) / sigma)
        np.fill_diagonal(K, 0.0)
        Pm = K / np.maximum(K.sum(1, keepdims=True), 1e-300)
        pi = (Pm * same).sum(1)
        grad = np.zeros(p)
        for l in range(p):
            Dl = np.abs(X[:, l][:, None] - X[:, l][None, :])
            a = (Pm * Dl).sum(1)
            b = (Pm * same * Dl).sum(1)
            grad[l] = 2 * w[l] * ((pi * a - b).sum() / sigma - lam)
        w = w + lr * grad / n
    return np.abs(w)


class _Base:
    def __init__(self, k_range=None, clf=None, cv=5, seed=0, lam=1.0):
        self.k_range = k_range; self.clf = clf; self.cv = cv; self.seed = seed; self.lam = lam

    def _clf(self):
        return self.clf if self.clf is not None else make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

    def _score(self, X, y, cols):
        skf = StratifiedKFold(self.cv, shuffle=True, random_state=self.seed)
        return cross_val_score(self._clf(), X[:, cols], y, cv=skf, scoring="roc_auc").mean()


class INCA(_Base):
    def fit(self, X, y):
        X = np.nan_to_num(np.asarray(X, float)); y = np.asarray(y)
        self.weights_ = nca_weights(X, y, lam=self.lam, seed=self.seed)
        order = np.argsort(-self.weights_)
        p = X.shape[1]
        ks = self.k_range or sorted(set([k for k in (2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80, 120) if k <= p] + [p]))
        self.curve_ = []
        for k in ks:
            self.curve_.append((k, self._score(X, y, order[:k])))
        kbest = max(self.curve_, key=lambda t: t[1])[0]
        self.support_ = order[:kbest]
        return self

    def transform(self, X):
        return np.nan_to_num(np.asarray(X, float))[:, self.support_]


class CWINCA(_Base):
    def __init__(self, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99), **kw):
        super().__init__(**kw); self.thresholds = thresholds

    def fit(self, X, y):
        X = np.nan_to_num(np.asarray(X, float)); y = np.asarray(y)
        self.weights_ = nca_weights(X, y, lam=self.lam, seed=self.seed)
        order = np.argsort(-self.weights_)
        cw = np.cumsum(self.weights_[order]) / max(self.weights_.sum(), 1e-300)
        self.curve_ = []
        for th in self.thresholds:
            k = int(np.searchsorted(cw, th) + 1)
            k = max(2, min(k, X.shape[1]))
            self.curve_.append((th, k, self._score(X, y, order[:k])))
        th, k, _ = max(self.curve_, key=lambda t: t[2])
        self.threshold_ = th
        self.support_ = order[:k]
        return self

    def transform(self, X):
        return np.nan_to_num(np.asarray(X, float))[:, self.support_]
