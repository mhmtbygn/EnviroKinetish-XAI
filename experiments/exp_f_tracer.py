"""Experiment F1: EPA field tracer breakthrough curve (Field 2020 dataset).

All model families are fitted to the same observations with the same estimator
(variable projection, free baseline and mass, optional lag).  Evaluation:
full-window fit quality, information criteria with an autocorrelation-corrected
effective sample size, and two temporal hold-out forecasts of the tail."""
import time

import numpy as np
import pandas as pd

from envirokinetish import baselines as bl
from envirokinetish import datasets
from envirokinetish import kinetics as kn
from envirokinetish import memory


def acf1(x):
    x = x - x.mean()
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))


def mrmt_graph(theta, n_rates):
    """Explicit compartment matrix of the fitted MRMT chain (mobile tanks + reservoirs)."""
    tau, n = theta[0], int(round(theta[1]))
    betas = theta[2::2][:n_rates]; alphas = theta[3::2][:n_rates]
    k = n / tau
    N = n * (1 + n_rates)
    K = np.zeros((N, N)); d = np.zeros(N)
    names, hidden = [], []
    for i in range(n):
        names.append(f"mobile{i + 1}"); hidden.append(False)
    for r in range(n_rates):
        for i in range(n):
            names.append(f"res{r + 1}_{i + 1}"); hidden.append(True)
    for i in range(n):
        if i + 1 < n:
            K[i, i + 1] = k
        else:
            d[i] = k          # outlet = export from the system
        for r in range(n_rates):
            s = n * (1 + r) + i
            K[i, s] = betas[r] * alphas[r]
            K[s, i] = alphas[r]
    return K, d, names, np.array(hidden)


def graph_xai(K, d, hidden, names):
    A = kn.state_matrix(K, d)
    n = A.shape[0]
    m0 = np.zeros(n); m0[0] = 1.0
    R = kn.resolvent(A); z = R @ m0
    T = z.sum()
    obs = [i for i in range(n) if not hidden[i]]
    out = {"mean_residence_time_d": T, "hidden_time_share": z[hidden].sum() / T}
    if hidden.any():
        out["memory_index"] = memory.memory_index(A, obs)
        out["memory_time_d"] = memory.memory_time(A, obs)
        Kint = memory.integrated_kernel(A, obs)
        out["integrated_kernel_trace"] = float(np.trace(Kint))
    S, E = kn.edge_sensitivity(A, m0, np.ones(n), kn.edge_list(K))
    rows = [{"edge": f"{names[i]}->{names[j]}", "type": ("uptake" if (not hidden[i] and hidden[j]) else
                                                         "release" if (hidden[i] and not hidden[j]) else "conduit"),
             "dT_dk": S[q, 0], "elasticity": S[q, 0] * K[i, j] / T} for q, (i, j) in enumerate(E)]
    rem = kn.removal_sensitivity(A, m0, np.ones(n)[:, None])[:, 0]
    return out, pd.DataFrame(rows), rem


def run(folder, out, seed=11, fast=False):
    rng = np.random.default_rng(seed)
    D = datasets.load_epa_btc(folder)
    t, c = D["t_days"], D["c"]
    bg = D["background"]
    noise = {"n_obs": t.size, "n_flagged_removed": D["n_flagged"], "t_first": t.min(), "t_last": t.max(),
             "dt_hours": float(np.median(np.diff(t)) * 24), "c_max": c.max(), "t_peak": t[np.argmax(c)],
             "background_sd": float(bg.std()), "background_diff_sd": float(np.diff(bg).std() / np.sqrt(2)),
             "background_acf1": acf1(bg)}
    sub = np.zeros(t.size, bool); sub[::4] = True       # 2-hour grid for estimation
    reg = bl.registry()
    late = ["MRMT 1-rate (graph M23 chain)", "Sequential trap (graph M29)"]
    names = [m for m in reg if m not in late] + late   # nested models last, with informed starts
    windows = {"full": t.max() + 1, "cal110": 110.0, "cal100": 100.0}
    rows, fits = [], {}
    for nm in names:
        slow = nm in ("Michaelis-Menten elimination", "Haldane elimination") or "graph M" in nm
        for wname, tcut in windows.items():
            t0 = time.time()
            mask = sub & (t <= tcut)
            inits = None
            if nm in late and ("MRMT 2-rate (graph)", wname) in fits:
                f2 = fits[("MRMT 2-rate (graph)", wname)]; th2 = f2["theta"]; fa = fits[("ADE (inverse Gaussian)", wname)]
                if nm.startswith("MRMT 1"):
                    inits = [[th2[0], th2[1], th2[2], th2[3], f2["t0"]], [th2[0], th2[1], th2[4], th2[5], f2["t0"]],
                             [fa["theta"][0] / 2, max(fa["theta"][1] / 2, 1.0), 1.0, 0.05, fa["t0"]]]
                else:
                    inits = [[th2[0], min(th2[1], 29), th2[3] * th2[2], th2[3], f2["t0"]],
                             [th2[0], min(th2[1], 29), th2[5] * th2[4], th2[5], f2["t0"]],
                             [fa["theta"][0] / 2, min(max(fa["theta"][1] / 2, 1.0), 29), 0.2, 0.02, fa["t0"]]]
            f = bl.fit_pulse(nm, t, c, mask, rng, lag=True, n_starts=(4 if slow else 10) if not fast else 3, inits=inits)
            yhat = f["predict"](t)
            fits[(nm, wname)] = f
            r = {"model": nm, "family": f["family"], "window": wname, "k": f["k"], "informed_starts": inits is not None,
                 "theta": np.round(f["theta"], 5).tolist(), "t0": f["t0"], "seconds": time.time() - t0}
            cal = t <= tcut
            res = yhat[cal] - c[cal]
            rss = float(np.sum(res ** 2)); ncal = int(cal.sum())
            rho = acf1(res)
            neff = ncal * (1 - rho) / (1 + rho)
            r.update({"cal_RMSE": float(np.sqrt(rss / ncal)), "acf1_resid": rho, "n_eff": neff,
                      "AIC_eff": neff * np.log(rss / ncal) + 2 * f["k"],
                      "BIC_eff": neff * np.log(rss / ncal) + f["k"] * np.log(neff)})
            if wname == "full":
                r.update(bl.metrics(c, yhat, t, tail_from=120.0))
            else:
                ho = t > tcut
                m = bl.metrics(c[ho], yhat[ho], t[ho])
                r.update({"holdout_RMSE": m["RMSE"], "holdout_MAE": m["MAE"], "holdout_bias": float(np.mean(yhat[ho] - c[ho])),
                          "holdout_int_err": m["int_err"]})
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_f_tracer_models.csv", index=False)
    # ---- block bootstrap (residual blocks of one day) for the four best full-window models
    full = df[df.window == "full"].sort_values("AIC_eff")
    top = full.model.tolist()[:4]
    boot = []
    blk = 12  # one day on the 2-hour grid
    bands = {}
    for nm in top:
        f = fits[(nm, "cal110")]
        cal = sub & (t <= 110)
        tc = t[cal]; res = c[cal] - f["predict"](tc)
        preds = []
        B = (60 if "graph M" not in nm else 30) if not fast else 5
        for b in range(B):
            starts = rng.integers(0, res.size - blk, int(np.ceil(res.size / blk)))
            eb = np.concatenate([res[s:s + blk] for s in starts])[: res.size]
            yb = f["predict"](tc) + eb
            cb = c.copy(); cb[np.nonzero(cal)[0]] = yb
            fb = bl.fit_pulse(nm, t, cb, cal, rng, lag=True, n_starts=0,
                              inits=[list(f["theta"]) + [f["t0"]]])   # warm start at the calibrated fit
            # predictive draw: model + a resampled block of residual noise
            p = fb["predict"](t)
            if (not np.all(np.isfinite(p))) or np.max(np.abs(p)) > 10 * np.max(np.abs(c)) or fb["cost"] > 10 * f["cost"]:
                continue  # discard a failed bootstrap refit (counted below)
            starts2 = rng.integers(0, res.size - blk, int(np.ceil(t.size / 4 / blk)) + 2)
            e2 = np.repeat(np.concatenate([res[s:s + blk] for s in starts2]), 4)[: t.size]
            preds.append(p + e2)
        P = np.array(preds)
        lo, hi = np.percentile(P, [2.5, 97.5], axis=0)
        ho = t > 110
        cover = float(np.mean((c[ho] >= lo[ho]) & (c[ho] <= hi[ho])))
        bands[nm] = (lo, hi, fits[(nm, "cal110")]["predict"](t))
        boot.append({"model": nm, "B": B, "B_valid": len(preds), "holdout_PI95_coverage": cover,
                     "mean_PI_width": float(np.mean(hi[ho] - lo[ho]))})
    dboot = pd.DataFrame(boot)
    dboot.to_csv(f"{out}/exp_f_tracer_bootstrap.csv", index=False)
    # ---- XAI of the fitted graph (MRMT) models
    xai = {}
    for nm, nr in (("MRMT 1-rate (graph M23 chain)", 1), ("MRMT 2-rate (graph)", 2)):
        f = fits[(nm, "full")]
        K, d, gnames, hidden = mrmt_graph(f["theta"], nr)
        summ, edges, rem = graph_xai(K, d, hidden, gnames)
        summ["lag_t0_d"] = f["t0"]
        xai[nm] = (summ, edges)
        edges.to_csv(f"{out}/exp_f_tracer_xai_edges_{nr}rate.csv", index=False)
    pd.DataFrame({k: v[0] for k, v in xai.items()}).to_csv(f"{out}/exp_f_tracer_xai_summary.csv")
    pd.Series(noise).to_csv(f"{out}/exp_f_tracer_data_summary.csv")
    return df, dboot, fits, bands, xai, noise, (t, c)


def refit_informed(folder, out, seed=12):
    """Second pass for nested graph models that converged to poor local minima:
    informed starts derived from the fitted 2-rate MRMT and ADE models."""
    import json
    rng = np.random.default_rng(seed)
    D = datasets.load_epa_btc(folder)
    t, c = D["t_days"], D["c"]
    sub = np.zeros(t.size, bool); sub[::4] = True
    df = pd.read_csv(f"{out}/exp_f_tracer_models.csv")
    windows = {"full": t.max() + 1, "cal110": 110.0, "cal100": 100.0}
    new_rows, fits = [], {}
    for wname, tcut in windows.items():
        r2 = df[(df.model == "MRMT 2-rate (graph)") & (df.window == wname)].iloc[0]
        th2 = json.loads(r2.theta); t0 = r2.t0
        ra = df[(df.model == "ADE (inverse Gaussian)") & (df.window == wname)].iloc[0]
        tha = json.loads(ra.theta)
        inits = {
            "MRMT 1-rate (graph M23 chain)": [[th2[0], th2[1], th2[2], th2[3], t0], [th2[0], th2[1], th2[4], th2[5], t0],
                                              [th2[0] * (1 + th2[2]), max(th2[1], 1.0), 0.5, 0.05, t0],
                                              [tha[0] / 2, max(tha[1] / 2, 1.0), 1.0, 0.05, ra.t0]],
            "Sequential trap (graph M29)": [[th2[0], min(th2[1], 29), th2[3] * th2[2], th2[3], t0],
                                            [th2[0], min(th2[1], 29), th2[5] * th2[4], th2[5], t0],
                                            [tha[0] / 2, min(max(tha[1] / 2, 1.0), 59), 0.2, 0.02, ra.t0]],
        }
        mask = sub & (t <= tcut)
        for nm, ini in inits.items():
            f = bl.fit_pulse(nm, t, c, mask, rng, lag=True, n_starts=4, inits=ini)
            old = df[(df.model == nm) & (df.window == wname)].iloc[0]
            fits[(nm, wname)] = f
            yhat = f["predict"](t)
            cal = t <= tcut
            res = yhat[cal] - c[cal]; rss = float(np.sum(res ** 2)); ncal = int(cal.sum())
            rho = acf1(res); neff = ncal * (1 - rho) / (1 + rho)
            row = {"model": nm, "family": f["family"], "window": wname, "k": f["k"], "theta": np.round(f["theta"], 5).tolist(),
                   "t0": f["t0"], "seconds": np.nan, "cal_RMSE": float(np.sqrt(rss / ncal)), "acf1_resid": rho, "n_eff": neff,
                   "AIC_eff": neff * np.log(rss / ncal) + 2 * f["k"], "BIC_eff": neff * np.log(rss / ncal) + f["k"] * np.log(neff),
                   "refit": "informed starts"}
            if wname == "full":
                row.update(bl.metrics(c, yhat, t, tail_from=120.0))
            else:
                ho = t > tcut
                m = bl.metrics(c[ho], yhat[ho], t[ho])
                row.update({"holdout_RMSE": m["RMSE"], "holdout_MAE": m["MAE"], "holdout_bias": float(np.mean(yhat[ho] - c[ho])),
                            "holdout_int_err": m["int_err"]})
            if row["cal_RMSE"] < old.cal_RMSE:
                df = df[~((df.model == nm) & (df.window == wname))]
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                new_rows.append((nm, wname, old.cal_RMSE, row["cal_RMSE"]))
    df.to_csv(f"{out}/exp_f_tracer_models.csv", index=False)
    return df, new_rows, fits, (t, c)


def bootstrap_extra(folder, out, names, B=60, seed=13):
    """Moving-block bootstrap prediction intervals (calibration to day 110) for additional
    models; appended to exp_f_tracer_bootstrap.csv. Returns bands for plotting."""
    rng = np.random.default_rng(seed)
    D = datasets.load_epa_btc(folder)
    t, c = D["t_days"], D["c"]
    sub = np.zeros(t.size, bool); sub[::4] = True
    cal = sub & (t <= 110)
    blk = 12
    rows, bands = [], {}
    for nm in names:
        f = bl.fit_pulse(nm, t, c, cal, rng, lag=True, n_starts=10)
        tc = t[cal]; res = c[cal] - f["predict"](tc)
        preds = []
        for b in range(B):
            starts = rng.integers(0, res.size - blk, int(np.ceil(res.size / blk)))
            eb = np.concatenate([res[s:s + blk] for s in starts])[: res.size]
            cb = c.copy(); cb[np.nonzero(cal)[0]] = f["predict"](tc) + eb
            fb = bl.fit_pulse(nm, t, cb, cal, rng, lag=True, n_starts=0, inits=[list(f["theta"]) + [f["t0"]]])
            p = fb["predict"](t)
            if (not np.all(np.isfinite(p))) or np.max(np.abs(p)) > 10 * np.max(np.abs(c)) or fb["cost"] > 10 * f["cost"]:
                continue
            starts2 = rng.integers(0, res.size - blk, int(np.ceil(t.size / 4 / blk)) + 2)
            e2 = np.repeat(np.concatenate([res[s:s + blk] for s in starts2]), 4)[: t.size]
            preds.append(p + e2)
        P = np.array(preds)
        lo, hi = np.percentile(P, [2.5, 97.5], axis=0)
        ho = t > 110
        rows.append({"model": nm, "B": B, "B_valid": len(preds),
                     "holdout_PI95_coverage": float(np.mean((c[ho] >= lo[ho]) & (c[ho] <= hi[ho]))),
                     "mean_PI_width": float(np.mean(hi[ho] - lo[ho]))})
        bands[nm] = (lo, hi, f["predict"](t))
    old = pd.read_csv(f"{out}/exp_f_tracer_bootstrap.csv")
    pd.concat([old[~old.model.isin(names)], pd.DataFrame(rows)], ignore_index=True).to_csv(f"{out}/exp_f_tracer_bootstrap.csv", index=False)
    return pd.DataFrame(rows), bands
