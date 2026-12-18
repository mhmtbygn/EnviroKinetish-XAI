"""Experiment F2: DaRUS-3249 diffusion-sorption benchmark (numerical simulation data,
not experimental observations).  Calibration: dissolved concentration at one
sensor cell (x = 0.48) for t <= 2500 (train split).  Evaluation: temporal
extrapolation to t = 10000 (ext split) at the sensor; spatial prediction of all
26 cells; transfer to the test split (boundary concentration changed)."""
import time

import numpy as np
import pandas as pd
from scipy import special
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from envirokinetish import baselines as bl
from envirokinetish import datasets

SENSOR = 12


# ------------------------------------------------------------- classical rise curves
def ml_relax(t, tau, alpha):
    """1 - E_alpha(-(t/tau)^alpha) via Talbot: L{E_a(-l t^a)} = s^(a-1)/(s^a + l)."""
    lam = tau ** (-alpha)
    return 1 - bl.talbot(lambda s: s ** (alpha - 1) / (s ** alpha + lam), t)


RISE = {
    "Pseudo-first-order (Lagergren)": (lambda t, q, k: q * (1 - np.exp(-k * t)), [0.5, 1e-3], [1e-3, 1e-7], [2, 1]),
    "Pseudo-second-order": (lambda t, q, k: q * q * k * t / (1 + q * k * t), [0.5, 1e-2], [1e-3, 1e-8], [2, 10]),
    "Elovich": (lambda t, a, b: np.log1p(a * b * t) / b, [1e-3, 5], [1e-8, 1e-2], [10, 1e3]),
    "Weibull (JMAK-Avrami)": (lambda t, q, k, n: q * (1 - np.exp(-(k * t) ** n)), [0.5, 1e-3, 1], [1e-3, 1e-7, 0.1], [2, 1, 5]),
    "Gompertz": (lambda t, q, b, k: q * np.exp(-b * np.exp(-k * t)), [0.5, 3, 1e-3], [1e-3, 1e-2, 1e-7], [2, 1e3, 1]),
    "Logistic (Verhulst)": (lambda t, q, tm, r: q / (1 + np.exp(-r * (t - tm))), [0.5, 300, 1e-2], [1e-3, 1, 1e-6], [2, 1e5, 1]),
    "Hill": (lambda t, q, K, n: q * t ** n / (K ** n + t ** n), [0.5, 300, 1], [1e-3, 1, 0.1], [2, 1e6, 5]),
    "Michaelis-Menten / Monod hyperbola": (lambda t, q, K: q * t / (K + t), [0.5, 300], [1e-3, 1e-2], [2, 1e7]),
    "Bateman two-step": (lambda t, q, k1, k2: q * (1 - (k2 * np.exp(-k1 * t) - k1 * np.exp(-k2 * t)) / (k2 - k1 + 1e-15)),
                         [0.5, 1e-2, 1e-3], [1e-3, 1e-7, 1e-8], [2, 1, 0.999]),
    "Fick/ADE erfc (semi-infinite)": (lambda t, c0, Da: c0 * special.erfc(0.48 / (2 * np.sqrt(Da * np.maximum(t, 1e-12)))),
                                      [1, 1e-4], [1e-3, 1e-9], [2, 1]),
    "Fractional relaxation (Mittag-Leffler)": (lambda t, q, tau, a: q * ml_relax(t, tau, a), [0.5, 300, 0.7],
                                               [1e-3, 1, 0.1], [2, 1e7, 1.0]),
}


def fit_rise(name, t, y, rng, n_starts=10):
    f, x0, lo, hi = RISE[name]
    lo, hi, x0 = np.log(lo), np.log(hi), np.log(x0)

    def res(x):
        p = f(t, *np.exp(x))
        return np.where(np.isfinite(p), p - y, 1e3)
    best = None
    for s in range(n_starts):
        xs = x0 if s == 0 else lo + rng.random(lo.size) * (hi - lo)
        r = least_squares(res, np.clip(xs, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=2000)
        if best is None or r.cost < best.cost:
            best = r
    th = np.exp(best.x)
    return th, (lambda tt: f(tt, *th))


# ------------------------------------------------------------- graph models (26-cell connectome)
def fv_rhs(kind):
    def rhs(t, c, kap, kL, kR, cb, a, b):
        R = {"linear": lambda c: 1 + a + 0 * c,
             "freundlich": lambda c: 1 + a * b * np.maximum(c, 1e-6) ** (b - 1),
             "langmuir": lambda c: 1 + a / (1 + b * np.maximum(c, 0)) ** 2}[kind](c)
        flux = np.zeros_like(c)
        flux[1:-1] = kap * (c[:-2] - 2 * c[1:-1] + c[2:])
        flux[0] = kap * (c[1] - c[0]) + kL * (cb - c[0])
        flux[-1] = kap * (c[-2] - c[-1]) - kR * c[-1]
        return flux / R
    return rhs


def simulate_fv(kind, th, t, cb):
    kap, kL, kR, a, b = th
    rhs = fv_rhs(kind)
    sol = solve_ivp(rhs, (0, t.max()), np.zeros(26), t_eval=t, method="BDF", rtol=1e-6, atol=1e-9,
                    args=(kap, kL, kR, cb, a, b))
    if not sol.success:
        return np.full((t.size, 26), np.nan)
    return sol.y.T


GRAPH = {  # name: (kind, x0, lo, hi) for [kap, kL, kR, a, b]
    "Graph-linear (reversible chain, M22^n)": ("linear", [0.3, 0.6, 0.3, 1.0, 1.0], [1e-3, 1e-3, 1e-4, 0.999, 0.999], [50, 100, 50, 1.001, 1.001]),
    "Graph-Freundlich (state-dependent Metzler)": ("freundlich", [0.3, 0.6, 0.3, 1.0, 0.8], [1e-3, 1e-3, 1e-4, 1e-3, 0.2], [50, 100, 50, 100, 1.0]),
    "Graph-Langmuir (state-dependent Metzler)": ("langmuir", [0.3, 0.6, 0.3, 1.0, 1.0], [1e-3, 1e-3, 1e-4, 1e-3, 1e-3], [50, 100, 50, 100, 100]),
}


def fit_graph(name, t, y, rng, n_starts=4):
    kind, x0, lo, hi = GRAPH[name]
    lo, hi, x0 = np.log(lo), np.log(hi), np.log(x0)

    def res(x):
        C = simulate_fv(kind, np.exp(x), t, 1.0)
        r = C[:, SENSOR] - y
        return np.where(np.isfinite(r), r, 1e3)
    best = None
    for s in range(n_starts):
        xs = x0 if s == 0 else lo + rng.random(lo.size) * (hi - lo)
        r = least_squares(res, np.clip(xs, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    return np.exp(best.x), kind


def run(root, out, seed=5, fast=False):
    rng = np.random.default_rng(seed)
    rows, store = [], {}
    lin_te = datasets.load_darus(root, "linear", "test")["sample_c"]
    lin_ex = datasets.load_darus(root, "linear", "ext")["sample_c"]
    # boundary concentration of the test split: exact ratio for the linear (superposable) case
    cb_test = float(np.median(lin_te[-200:, 0] / lin_ex[-200:, 0]))
    for iso in ("linear", "freundlich", "langmuir"):
        tr = datasets.load_darus(root, iso, "train")
        ex = datasets.load_darus(root, iso, "ext")
        te = datasets.load_darus(root, iso, "test")
        t_tr = tr["t_series"]; y_tr = tr["sample_c"][:, SENSOR]
        t_ex = ex["t_series"]; Y_ex = ex["sample_c"]
        t_te = te["t_series"]; Y_te = te["sample_c"]
        for nm in RISE:
            t0 = time.time()
            th, pred = fit_rise(nm, t_tr, y_tr, rng, n_starts=4 if fast else 10)
            p_tr, p_ex = pred(t_tr), pred(t_ex)
            ext = t_ex > t_tr.max()
            rows.append({"isotherm": iso, "model": nm, "class": "classical", "k": len(th),
                         "train_RMSE": float(np.sqrt(np.mean((p_tr - y_tr) ** 2))),
                         "extrap_RMSE": float(np.sqrt(np.mean((p_ex[ext] - Y_ex[ext, SENSOR]) ** 2))),
                         "extrap_maxabs": float(np.max(np.abs(p_ex[ext] - Y_ex[ext, SENSOR]))),
                         "test_RMSE_scaled": float(np.sqrt(np.mean((cb_test * p_ex - Y_te[:, SENSOR]) ** 2))),
                         "spatial_RMSE": np.nan, "seconds": time.time() - t0, "theta": np.round(th, 6).tolist()})
            store[(iso, nm)] = p_ex
        for nm in GRAPH:
            t0 = time.time()
            th, kind = fit_graph(nm, t_tr, y_tr, rng, n_starts=2 if fast else 4)
            C_ex = simulate_fv(kind, th, t_ex, 1.0)
            C_te = simulate_fv(kind, th, t_te, cb_test)
            ext = t_ex > t_tr.max()
            trm = t_ex <= t_tr.max()
            rows.append({"isotherm": iso, "model": nm, "class": "EnviroKinetish graph", "k": 5 if kind != "linear" else 3,
                         "train_RMSE": float(np.sqrt(np.mean((C_ex[trm, SENSOR] - Y_ex[trm, SENSOR]) ** 2))),
                         "extrap_RMSE": float(np.sqrt(np.mean((C_ex[ext, SENSOR] - Y_ex[ext, SENSOR]) ** 2))),
                         "extrap_maxabs": float(np.max(np.abs(C_ex[ext, SENSOR] - Y_ex[ext, SENSOR]))),
                         "test_RMSE_scaled": float(np.sqrt(np.mean((C_te[:, SENSOR] - Y_te[:, SENSOR]) ** 2))),
                         "spatial_RMSE": float(np.sqrt(np.mean((C_ex - Y_ex) ** 2))),
                         "test_spatial_RMSE": float(np.sqrt(np.mean((C_te - Y_te) ** 2))),
                         "seconds": time.time() - t0, "theta": np.round(th, 6).tolist()})
            store[(iso, nm)] = C_ex[:, SENSOR]
            store[(iso, nm, "field")] = C_ex
        store[(iso, "obs")] = (t_ex, Y_ex[:, SENSOR], t_tr.max(), Y_ex)
        store[(iso, "cb_test")] = cb_test
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_f_darus_models.csv", index=False)
    return df, store
