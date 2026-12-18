"""Experiment Q: prediction intervals and external (temporal) validation for the
EPA tracer breakthrough curve, using the stored v1.0 fits (no refitting).

For each calibration window (t <= 110 d, t <= 100 d) and each model:
  * scaled split-conformal interval: nonconformity |c - yhat| / (|yhat| + s_bg)
    on the receding limb of the calibration window (t in [t_cut - 50, t_cut]);
    95% quantile with finite-sample correction; interval yhat +- q (|yhat| + s_bg);
  * block-conformal variant: nonconformity = maxima over one-day blocks (a
    conservative fix for serial correlation);
  * Akaike-weighted model averaging (weights from the calibration-window AIC_eff)
    with the same conformal calibration applied to the averaged prediction.
Scores on the hold-out tail (t > t_cut): empirical coverage, mean width,
interval (Winkler) score, RMSE."""
import pickle

import numpy as np
import pandas as pd


def winkler(y, lo, hi, a=0.05):
    w = hi - lo
    return float(np.mean(w + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)))


def conformal(t, c, yhat, tcut, s_bg, block=None, alpha=0.05, span=50.0):
    cal = (t <= tcut) & (t >= tcut - span)
    s = np.abs(yhat) + s_bg
    r = np.abs(c - yhat) / s
    if block:
        tt = t[cal]; rr = r[cal]
        ids = np.floor((tt - tt.min()) / block).astype(int)
        scores = np.array([rr[ids == k].max() for k in np.unique(ids)])
    else:
        scores = r[cal]
    n = len(scores)
    q = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    return yhat - q * s, yhat + q * s, q, n


def run(cache, models_csv, data_summary_csv, out):
    D = pickle.load(open(cache, "rb"))
    t, c = D["t"], D["c"]
    s_bg = float(pd.read_csv(data_summary_csv, index_col=0).loc["background_sd"].iloc[0])
    dfm = pd.read_csv(models_csv)
    rows = []
    for win, tcut in (("cal110", 110.0), ("cal100", 100.0)):
        ho = t > tcut
        sub = dfm[dfm.window == win].dropna(subset=["AIC_eff"])
        preds = {}
        for nm in sub.model:
            key = f"{nm}|{win}"
            if key in D["pred"] and np.all(np.isfinite(D["pred"][key])):
                preds[nm] = np.asarray(D["pred"][key], float)
        aic = sub.set_index("model").loc[list(preds), "AIC_eff"]
        wts = np.exp(-0.5 * (aic - aic.min())); wts = wts / wts.sum()
        ybma = sum(wts[nm] * preds[nm] for nm in preds)
        top4 = list(aic.sort_values().index[:4])
        cands = dict(preds); cands["Akaike-weighted average"] = ybma
        cands["Equal-weight ensemble of 4 lowest-AIC models"] = sum(preds[nm] for nm in top4) / 4.0
        # structural envelope: union of the scaled conformal intervals of the 4 lowest-AIC models
        los, his = [], []
        for nm in top4:
            lo_, hi_, _, _ = conformal(t, c, preds[nm], tcut, s_bg, block=1.0)
            los.append(lo_); his.append(hi_)
        lo_u, hi_u = np.min(los, 0), np.max(his, 0)
        rows.append(dict(window=win, model="Union of 4 lowest-AIC models (" + ", ".join(top4) + ")", method="structural envelope (block-conformal)",
                         holdout_coverage=float(np.mean((c[ho] >= lo_u[ho]) & (c[ho] <= hi_u[ho]))),
                         mean_width=float(np.mean(hi_u[ho] - lo_u[ho])), winkler=winkler(c[ho], lo_u[ho], hi_u[ho]),
                         holdout_RMSE=np.nan))
        for nm, yh in cands.items():
            for variant, blk in (("scaled split-conformal", None), ("block-conformal (1 d)", 1.0)):
                lo, hi, q, ncal = conformal(t, c, yh, tcut, s_bg, block=blk)
                rows.append(dict(window=win, model=nm, method=variant, akaike_weight=float(wts.get(nm, np.nan)) if nm in wts else np.nan,
                                 n_cal_scores=ncal, q=q, holdout_coverage=float(np.mean((c[ho] >= lo[ho]) & (c[ho] <= hi[ho]))),
                                 mean_width=float(np.mean(hi[ho] - lo[ho])), winkler=winkler(c[ho], lo[ho], hi[ho]),
                                 holdout_RMSE=float(np.sqrt(np.mean((yh[ho] - c[ho]) ** 2)))))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/exp_q_tracer_conformal.csv", index=False)
    # v1.0 bootstrap bands for comparison (cal110)
    comp = []
    ho = t > 110
    for nm, (lo, hi, yh) in D["bands"].items():
        comp.append(dict(window="cal110", model=nm, method="v1.0 block bootstrap",
                         holdout_coverage=float(np.mean((c[ho] >= lo[ho]) & (c[ho] <= hi[ho]))),
                         mean_width=float(np.mean(hi[ho] - lo[ho])), winkler=winkler(c[ho], lo[ho], hi[ho])))
    dc = pd.DataFrame(comp); dc.to_csv(f"{out}/exp_q_tracer_bootstrap_reference.csv", index=False)
    return df, dc, (t, c)


def ar1_interval(t, c, yhat, tcut, s_bg, alpha=0.05, span=50.0):
    """Temporal-dependence-aware interval: AR(1) model of the scaled residual
    on the calibration receding limb; h-step forecast mean phi^h e_last and
    variance sigma^2 (1 - phi^{2h}) / (1 - phi^2).  Uses calibration data only."""
    from scipy.stats import norm
    cal = (t <= tcut) & (t >= tcut - span)
    s = np.abs(yhat) + s_bg
    e = ((c - yhat) / s)[cal]
    phi = float(np.clip(np.corrcoef(e[:-1], e[1:])[0, 1], 0, 0.9999))
    sig = float(np.std(e[1:] - phi * e[:-1]))
    dt = float(np.median(np.diff(t[cal])))
    h = np.maximum((t - tcut) / dt, 0)
    mu = (phi ** h) * e[-1]
    sd = sig * np.sqrt((1 - phi ** (2 * h)) / max(1 - phi ** 2, 1e-12))
    sd = np.where(h > 0, sd, np.std(e))
    z = norm.ppf(1 - alpha / 2)
    return yhat + s * (mu - z * sd), yhat + s * (mu + z * sd), phi, sig


def temporal(cache, models_csv, data_summary_csv, out):
    D = pickle.load(open(cache, "rb")); t, c = D["t"], D["c"]
    s_bg = float(pd.read_csv(data_summary_csv, index_col=0).loc["background_sd"].iloc[0])
    rows = []
    for win, tcut in (("cal110", 110.0), ("cal100", 100.0)):
        ho = t > tcut
        for nm in ("MRMT 2-rate (graph)", "Sequential trap (graph M29)", "ADE (inverse Gaussian)", "Fractional chain (Caputo)"):
            yh = np.asarray(D["pred"][f"{nm}|{win}"], float)
            # decorrelation length of calibration residuals -> block length for block conformal
            cal = (t <= tcut) & (t >= tcut - 50)
            e = (c - yh)[cal]; e = e - e.mean()
            ac = np.correlate(e, e, "full")[len(e) - 1:] / (e.var() * len(e))
            lag = int(np.argmax(ac < np.exp(-1))) if np.any(ac < np.exp(-1)) else len(e) // 4
            blk = max(lag * float(np.median(np.diff(t[cal]))), 1 / 48)
            for meth, fn in (("block-conformal, decorrelation-length blocks", lambda: conformal(t, c, yh, tcut, s_bg, block=blk)[:2]),
                             ("AR(1) horizon-dependent", lambda: ar1_interval(t, c, yh, tcut, s_bg)[:2])):
                lo, hi = fn()
                rows.append(dict(window=win, model=nm, method=meth, block_days=blk if "block" in meth else np.nan,
                                 nominal=0.95, holdout_coverage=float(np.mean((c[ho] >= lo[ho]) & (c[ho] <= hi[ho]))),
                                 mean_width=float(np.mean(hi[ho] - lo[ho])), winkler=winkler(c[ho], lo[ho], hi[ho])))
    df = pd.DataFrame(rows); df.to_csv(f"{out}/exp_q_tracer_temporal.csv", index=False)
    return df
