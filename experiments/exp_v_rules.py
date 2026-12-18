"""Experiment V: exact finite-change rule against the first-order sign rule (Table 9 and
Supplementary Tables S58 and S38 text).

Regenerates the paradox-label sets of Experiment P (A seed 101, n = 1,500; B1 202, B2 303
and B3 404, n = 400 each) without feature extraction (features use no random numbers), and
reports for every set and label:
  * errors of the exact rule, the sign-only first-order rule and the first-order rule with a
    relative tolerance of 1e-12 on the potential differences;
  * a tolerance sweep (0 to 1e-7);
  * balanced accuracy, sensitivity, specificity, MCC, PR-AUC and confusion counts, with
    2,000-resample percentile bootstrap intervals of BA (seed 2026);
  * repeated timing of the exact rule and of refactorization labelling on set A.

Signs of potential differences at round-off level depend on the BLAS/LAPACK build, so the
sign-only counts can differ by one or two between computing environments; the tolerance
counts do not.

    python experiments/exp_v_rules.py            # writes results/tables_v12/ (or: python run.py --rules)
"""
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from envirokinetish import kinetics as kn  # noqa: E402
import exp_ml  # noqa: E402
import exp_p_ml as PM  # noqa: E402

SETS = [("A", 1500, 101), ("B1", 400, 202), ("B2", 400, 303), ("B3", 400, 404)]
TOL = 1e-12
OUT = os.path.join(os.path.dirname(HERE), "results", "tables_v12")


def networks(kind, n_graphs, seed):
    """Same random-number sequence as exp_p_ml.make."""
    rng = np.random.default_rng(seed); nets = []
    while len(nets) < n_graphs:
        K, d = PM.gen(kind, rng); n = K.shape[0]
        A = kn.state_matrix(K, d)
        src = int(rng.integers(n)); m0 = np.eye(n)[src]
        z0 = kn.resolvent(A) @ m0
        cand = [v for v in range(n) if v != src and z0[v] > 1e-12 * z0.max()]
        if not cand:
            continue
        rec = int(rng.choice(cand))
        nets.append((K, d, A, m0, rec))
    return nets


def metrics(y, p, rng, B=2000):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        vals.append(balanced_accuracy_score(y[i], p[i]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return dict(ba=balanced_accuracy_score(y, p), ba_lo=lo, ba_hi=hi, sens=tp / (tp + fn), spec=tn / (tn + fp),
                mcc=matthews_corrcoef(y, p), prauc=average_precision_score(y, p), tp=tp, fn=fn, fp=fp, tn=tn)


def main(timing_repeats=7):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows, sweep, data = [], [], {}
    for kind, nn, seed in SETS:
        nets = networks(kind, nn, seed)
        Y = np.array([exp_ml.labels(*x) for x in nets])
        EX = np.array([PM.exact_rule(*x) for x in nets])
        R0 = np.array([PM.analytic_rule(*x) for x in nets]).astype(int)
        RT = np.array([PM.analytic_rule(*x, tol=TOL) for x in nets]).astype(int)
        data[kind] = (nets, Y)
        for t, task in enumerate(("P1", "P3")):
            y = Y[:, t]
            for name, P in (("exact rule", EX), ("first-order rule", R0), ("first-order rule, tol 1e-12", RT)):
                r = dict(set=kind, task=task, method=name, n=len(y), errors=int((P[:, t] != y).sum()))
                if len(set(y)) == 2:
                    r.update(metrics(y, P[:, t], rng))
                rows.append(r)
        print(kind, "errors (P1, P3): exact", (EX != Y).sum(0), "sign-only", (R0 != Y).sum(0), "tol", (RT != Y).sum(0), flush=True)
    for tol in (0.0, 1e-14, 1e-13, 2e-13, 1e-12, 1e-11, 1e-10, 1e-9, 5e-9, 1e-8, 1e-7):
        e = np.zeros(2, int)
        for kind, (nets, Y) in data.items():
            P = np.array([PM.analytic_rule(*x, tol=tol) for x in nets])
            e += (P != Y).sum(0)
        sweep.append(dict(tol=tol, P1_errors=int(e[0]), P3_errors=int(e[1])))
    nets, _ = data["A"]; te, tr = [], []
    for _ in range(timing_repeats):
        t0 = time.perf_counter(); [PM.exact_rule(*x) for x in nets]; te.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); [exp_ml.labels(*x) for x in nets]; tr.append(time.perf_counter() - t0)
    timing = pd.DataFrame(dict(repeat=range(1, timing_repeats + 1), exact_rule_s=te, refactorization_s=tr))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "exp_v_rules_metrics.csv"), index=False)
    pd.DataFrame(sweep).to_csv(os.path.join(OUT, "exp_v_tolerance_sweep.csv"), index=False)
    timing.to_csv(os.path.join(OUT, "exp_v_timing_setA.csv"), index=False)
    print(pd.DataFrame(sweep).to_string(index=False))
    print("timing set A, median of %d: exact %.3f s, refactorization %.3f s" % (timing_repeats, np.median(te), np.median(tr)))
    print("environment:", platform.python_version(), "numpy", np.__version__, platform.platform())


if __name__ == "__main__":
    main()
