"""Experiment R: real operate/shut-down intervention cycles (soil vapour extraction).

Data: Table 1 of Brusseau, Rohay and Truex (2010), Ground Water Monitoring &
Remediation 30(3):57-64, doi:10.1111/j.1745-6592.2010.01286.x (open-access
author manuscript PMC3600985).  Mass flux (kg/day) of carbon tetrachloride at
two Hanford SVE sites (Z9: 10 cycles, Z1: 11 cycles): initial operation (MFm),
asymptotic operation (MFa) and the non-operation (rebound) period (MFr).
Values transcribed by hand from the published table; NA kept as missing.

Scale-free predictions tested (cycle durations are not tabulated, so no
time-resolved fit is attempted):
  T1  pure-removal safety (Theorem S12 + Kamke): repeated extraction never
      raises the hidden source, so the asymptotic flux MFa, proportional to the
      source burden in a linear model, is non-increasing across cycles up to
      noise  -> negative trend of log MFa.
  T2  single-rate linear source: MFa and MFr are both proportional to the same
      source burden, so MFr/MFa is constant across cycles; a multi-rate (hidden
      reservoir / memory) source predicts an increasing MFr/MFa as fast domains
      deplete first.
  T3  ordering: during operation the vapour phase is kept near zero, so the
      source-to-vapour gradient is maximal and MFa >= MFr in every cycle."""
import numpy as np
import pandas as pd
from scipy import stats

NA = np.nan
DATA = {
    "Z9": [(1, 30.6, 7.9, 1.1), (2, 9.1, 6.7, 1.2), (3, 4.3, 2.5, 0.9), (4, 10.5, 2.9, 0.9), (5, 5.6, 3.3, 1.9),
           (6, 7.2, 1.8, NA), (7, 5.8, 2.3, 1.4), (8, 2.4, 1.7, 0.4), (9, 1.3, 1.0, 0.7), (10, 1.3, 1.2, 0.6)],
    "Z1": [(1, 7.6, 3.2, NA), (2, 2.6, 3.4, 1.1), (3, 4.0, 2.1, 0.4), (4, 3.6, 2.4, 0.2), (5, 2.5, 2.1, 0.3),
           (6, 2.1, 1.7, 0.5), (7, 1.2, 0.8, 0.3), (8, 1.1, 1.1, 0.2), (9, 1.0, 0.9, 0.3), (10, 1.3, 0.6, 0.1),
           (11, 1.5, 1.3, 0.3)],
}


def table():
    rows = []
    for site, recs in DATA.items():
        for cyc, mfm, mfa, mfr in recs:
            rows.append(dict(site=site, cycle=cyc, MFm=mfm, MFa=mfa, MFr=mfr))
    return pd.DataFrame(rows)


def run(n_boot=20000, seed=0):
    df = table()
    rng = np.random.default_rng(seed)
    res = []
    for site, g in df.groupby("site"):
        g = g.sort_values("cycle")
        c = g.cycle.values.astype(float)
        la = np.log(g.MFa.values)
        ok = np.isfinite(g.MFr.values)
        lr = np.log(g.MFr.values[ok]); cr = c[ok]
        ratio = (g.MFr / g.MFa).values[ok]
        sa = stats.linregress(c, la); sr = stats.linregress(cr, lr)
        rho_a, p_a = stats.spearmanr(c, g.MFa.values)
        rho_q, p_q = stats.spearmanr(cr, ratio)
        tau_q, pt_q = stats.kendalltau(cr, ratio)
        # paired bootstrap of the slope difference (MFr decay slower than MFa?)
        idx = np.nonzero(ok)[0]
        diffs = []
        for _ in range(n_boot):
            b = rng.choice(idx, len(idx), replace=True)
            if len(set(c[b])) < 3:
                continue
            s1 = np.polyfit(c[b], la[b], 1)[0]; s2 = np.polyfit(c[b], np.log(g.MFr.values[b]), 1)[0]
            diffs.append(s2 - s1)
        diffs = np.array(diffs)
        res.append(dict(site=site, n_cycles=len(g), n_rebound=int(ok.sum()),
                        T1_slope_logMFa=sa.slope, T1_slope_p=sa.pvalue, T1_spearman=rho_a, T1_spearman_p=p_a,
                        T1_fold_decline_MFa=float(g.MFa.values[0] / g.MFa.values[-1]),
                        T2_slope_logMFr=sr.slope, T2_slope_p=sr.pvalue,
                        T2_ratio_first=float(ratio[0]), T2_ratio_last=float(ratio[-1]),
                        T2_ratio_spearman=rho_q, T2_ratio_spearman_p=p_q, T2_ratio_kendall=tau_q, T2_ratio_kendall_p=pt_q,
                        T2_slope_diff=float(sr.slope - sa.slope), T2_slope_diff_CI95_lo=float(np.percentile(diffs, 2.5)),
                        T2_slope_diff_CI95_hi=float(np.percentile(diffs, 97.5)),
                        T2_boot_P_diff_le_0=float(np.mean(diffs <= 0)),
                        T3_cycles_MFa_ge_MFr=int(np.sum(g.MFa.values[ok] >= g.MFr.values[ok])),
                        T3_MFm_ge_MFa=int(np.sum(g.MFm.values >= g.MFa.values))))
    # pooled: both sites, ratio trend with site-specific intercepts (rank-based)
    return df, pd.DataFrame(res)
