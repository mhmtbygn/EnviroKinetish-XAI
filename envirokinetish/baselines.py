"""Classical kinetic model families and graph-kinetic models for breakthrough data.

Pulse (impulse-response) families, each written as a unit-mass travel-time
density f(t) so that c(t) = b + M f(t - t0):
  ADE (advection-dispersion / Fokker-Planck)         inverse Gaussian
  Tanks-in-series / Erlang compartment chain           gamma
  Lognormal (stochastic-convective)                    lognormal
  JMAK-Avrami / Weibull                                Weibull density
  Bateman (one-compartment PK with absorption;
           radioactive parent-daughter chain)          bi-exponential
  Gompertz                                             Gompertz density
  Verhulst logistic / SIR-type incidence curve         logistic density
  Michaelis-Menten elimination (enzyme/nonlinear PK)   ODE
  Haldane (substrate-inhibited) elimination            ODE
  Fractional (Caputo) compartment chain                Laplace domain, Talbot
  MRMT (Haggerty-Gorelick) graph: chain + reservoirs   Laplace domain, Talbot
  Graph motifs (sequential trap, cycle release)        Laplace domain, Talbot
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# ------------------------------------------------------------- Talbot inversion
_M = 32
_k = np.arange(1, _M)
_th = _k * np.pi / _M
_delta = np.r_[2 * _M / 5, 2 * _k * np.pi / 5 * (1 / np.tan(_th) + 1j)]
_gamma = np.r_[0.5 * np.exp(_delta[0]),
               (1 + 1j * _th * (1 + 1 / np.tan(_th) ** 2) - 1j / np.tan(_th)) * np.exp(_delta[1:])]


def talbot(F, t):
    """Fixed Talbot inversion (Abate & Valko 2004) of F(s) at t > 0 (vectorized)."""
    t = np.atleast_1d(np.asarray(t, float))
    out = np.zeros_like(t)
    pos = t > 0
    tt = t[pos][:, None]
    s = _delta[None, :] / tt
    out[pos] = (0.4 / t[pos]) * np.real(np.sum(_gamma[None, :] * F(s), axis=1))
    return out


# ------------------------------------------------------------- pulse families
def f_ade(t, tau, pe):
    t = np.maximum(t, 1e-12)
    return np.sqrt(tau * pe / (4 * np.pi * t ** 3)) * np.exp(-pe * (tau - t) ** 2 / (4 * tau * t))


def f_gamma(t, k, theta):
    return stats.gamma.pdf(t, k, scale=theta)


def f_lognorm(t, mu, sig):
    return stats.lognorm.pdf(t, sig, scale=np.exp(mu))


def f_weibull(t, lam, kk):
    return stats.weibull_min.pdf(t, kk, scale=lam)


def f_bateman(t, ka, ke):
    t = np.maximum(t, 0)
    if abs(ka - ke) < 1e-9 * ka:
        return ka * ka * t * np.exp(-ka * t)
    return ka * ke / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))


def f_gompertz(t, b, c):
    t = np.maximum(t, 0)
    return b * c * np.exp(-c * t) * np.exp(-b * np.exp(-c * t)) / (1 - np.exp(-b))


def f_logistic(t, tm, r):
    x = np.exp(-r * (t - tm))
    return np.where(t > 0, r * x / (1 + x) ** 2, 0.0) / (1 - 1 / (1 + np.exp(r * tm)))


def _ode_elim(t, ka, vmax, km, ki=None):
    t = np.asarray(t, float)
    pos = t > 0

    def rhs(_, u):
        x, y = u
        el = vmax * y / (km + y + (0 if ki is None else y * y / ki))
        return [-ka * x, ka * x - el]

    out = np.zeros_like(t)
    if pos.any():
        sol = solve_ivp(rhs, (0, t[pos].max()), [1.0, 0.0], t_eval=t[pos], method="LSODA", rtol=1e-8, atol=1e-11)
        if sol.success and sol.y.shape[1] == pos.sum():
            out[pos] = sol.y[1]
        else:
            out[pos] = np.nan
    return out


def f_mm(t, ka, vmax, km):
    return _ode_elim(t, ka, vmax, km)


def f_haldane(t, ka, vmax, km, ki):
    return _ode_elim(t, ka, vmax, km, ki)


def f_frac_chain(t, tau, alpha, n):
    """Caputo fractional tanks: each D^alpha c_k = (c_{k-1} - c_k)/tau^alpha."""
    return talbot(lambda s: (1 + (tau * s) ** alpha) ** (-n), t)


def f_mrmt(t, tau, n, betas, alphas):
    """Chain of n mobile tanks (mean mobile time tau) each exchanging with
    first-order immobile reservoirs (capacity beta_j, rate alpha_j): exact graph TF."""
    betas = np.atleast_1d(betas); alphas = np.atleast_1d(alphas)

    def F(s):
        g = 1 + 0 * s
        for b, a in zip(betas, alphas):
            g = g + b * a / (s + a)
        return (1 + tau / n * s * g) ** (-n)
    return talbot(F, t)


def graph_tf(A, b_in, c_out, t):
    """c_out^T (sI - A)^{-1} b_in inverted with Talbot (generic graph)."""
    n = A.shape[0]
    t = np.atleast_1d(t)

    def F(s):
        sh = s.shape
        ss = s.ravel()
        out = np.empty(ss.size, complex)
        chunk = max(1, int(2e7 // (16 * n * n)))      # bound memory (about 320 MB per block)
        for k0 in range(0, ss.size, chunk):
            sk = ss[k0:k0 + chunk]
            M = sk[:, None, None] * np.eye(n)[None] - A[None]
            x = np.linalg.solve(M, np.broadcast_to(b_in.astype(complex), (sk.size, n))[..., None])[..., 0]
            out[k0:k0 + chunk] = x @ c_out
        return out.reshape(sh)
    return talbot(F, t)


def chain_with_trap(tau, n, kin, kout):
    """Sequential trap (M29 generalization): n mobile tanks, last tank exchanges
    with a hidden trap.  Returns (A, b_in, c_out) with outlet flux observation."""
    k = n / tau
    N = n + 1
    A = np.zeros((N, N))
    for i in range(n):
        A[i, i] -= k
        if i + 1 < n:
            A[i + 1, i] += k
    A[n - 1, n - 1] -= kin; A[n, n - 1] += kin
    A[n, n] -= kout; A[n - 1, n] += kout
    b = np.zeros(N); b[0] = 1
    c = np.zeros(N); c[n - 1] = k
    return A, b, c


def chain_with_loop(tau, n, kr, kback):
    """Cycle release (M24 generalization): conduit chain with a matrix loop
    tank_{n-1} -> matrix -> tank_0 (recirculation) and outlet flux."""
    k = n / tau
    N = n + 1
    A = np.zeros((N, N))
    for i in range(n):
        A[i, i] -= k
        if i + 1 < n:
            A[i + 1, i] += k
    A[n - 1, n - 1] -= kr; A[n, n - 1] += kr
    A[n, n] -= kback; A[0, n] += kback
    b = np.zeros(N); b[0] = 1
    c = np.zeros(N); c[n - 1] = k
    return A, b, c


# ------------------------------------------------------------- registry
def registry():
    """name -> (family label, density(t, *theta), x0, lower, upper, log-scale flags)."""
    return {
        "ADE (inverse Gaussian)": ("Gas/transport kinetics: advection-dispersion, Fokker-Planck",
                                   f_ade, [90, 20], [10, 0.5], [400, 2000]),
        "Tanks-in-series (gamma)": ("Compartmental/Erlang chain; nuclear decay chain",
                                    f_gamma, [10, 2], [0.5, 0.01], [500, 100]),
        "Lognormal": ("Stochastic-convective transport", f_lognorm, [4.4, 0.3], [2, 0.01], [6, 3]),
        "Weibull (JMAK-Avrami)": ("Crystallization/phase-transformation kinetics",
                                  f_weibull, [30, 2], [1, 0.3], [500, 20]),
        "Bateman (PK absorption / parent-daughter)": ("Pharmacokinetics (ADME); radioactive decay chain",
                                                      f_bateman, [0.3, 0.05], [1e-3, 1e-4], [50, 10]),
        "Gompertz": ("Biological growth kinetics", f_gompertz, [5, 0.1], [1e-2, 1e-3], [1e3, 5]),
        "Logistic (Verhulst/SIR)": ("Population and epidemiological kinetics",
                                    f_logistic, [10, 0.3], [0.1, 1e-3], [300, 10]),
        "Michaelis-Menten elimination": ("Enzyme kinetics / nonlinear PK", f_mm,
                                         [0.3, 0.05, 1.0], [1e-3, 1e-4, 1e-4], [50, 10, 1e3]),
        "Haldane elimination": ("Biological kinetics (substrate inhibition)", f_haldane,
                                [0.3, 0.05, 1.0, 1.0], [1e-3, 1e-4, 1e-4, 1e-4], [50, 10, 1e3, 1e3]),
        "Fractional chain (Caputo)": ("Fractional-order kinetics", lambda t, tau, a, n: f_frac_chain(t, tau, a, n),
                                      [3, 0.9, 8], [0.05, 0.2, 1], [200, 1.0, 60]),
        "MRMT 1-rate (graph M23 chain)": ("Multi-rate mass transfer = chain + hidden reservoirs",
                                          lambda t, tau, n, b1, a1: f_mrmt(t, tau, n, [b1], [a1]),
                                          [8, 10, 0.5, 0.1], [0.5, 1, 1e-3, 1e-4], [300, 200, 50, 10]),
        "MRMT 2-rate (graph)": ("Multi-rate mass transfer, two hidden reservoir classes",
                                lambda t, tau, n, b1, a1, b2, a2: f_mrmt(t, tau, n, [b1, b2], [a1, a2]),
                                [8, 10, 0.5, 0.3, 0.5, 0.02], [0.5, 1, 1e-3, 1e-4, 1e-3, 1e-5], [300, 200, 50, 10, 50, 10]),
        "Sequential trap (graph M29)": ("EnviroKinetish motif model",
                                        lambda t, tau, n, ki, ko: graph_tf(*chain_with_trap(tau, int(round(n)), ki, ko), t),
                                        [8, 10, 0.2, 0.05], [0.5, 1, 1e-4, 1e-5], [300, 30, 20, 10]),
        "Cycle release (graph M24)": ("EnviroKinetish motif model",
                                      lambda t, tau, n, kr, kb: graph_tf(*chain_with_loop(tau, int(round(n)), kr, kb), t),
                                      [8, 10, 0.05, 0.05], [0.5, 1, 1e-4, 1e-5], [300, 30, 20, 10]),
    }


def fit_pulse(name, t, c, t_fit_mask, rng, lag=True, n_starts=12, t_lag_max=None, inits=None):
    """Variable-projection least squares: baseline b and mass M are solved linearly,
    nonlinear parameters (log-transformed, plus optional lag t0) by trust region."""
    fam, f, x0, lo, hi = registry()[name]
    lo = np.log(np.asarray(lo, float)); hi = np.log(np.asarray(hi, float)); x0 = np.log(np.asarray(x0, float))
    tf = t[t_fit_mask]; cf = c[t_fit_mask]
    t_lag_max = t_lag_max if t_lag_max is not None else tf.min() * 0.999
    if lag:
        lo = np.r_[lo, 0.0]; hi = np.r_[hi, t_lag_max]; x0 = np.r_[x0, 0.9 * t_lag_max]

    def unpack(x):
        th = np.exp(x[: len(x) - (1 if lag else 0)])
        t0 = x[-1] if lag else 0.0
        return th, t0

    def design(x, tt):
        th, t0 = unpack(x)
        g = f(tt - t0, *th)
        return g

    def resid(x):
        g = design(x, tf)
        if not np.all(np.isfinite(g)) or g.max() <= 0:
            return np.full(tf.size, 1e3)
        X = np.c_[np.ones_like(g), g]
        beta, *_ = np.linalg.lstsq(X, cf, rcond=None)
        if beta[1] < 0:
            return np.full(tf.size, 1e3)
        return X @ beta - cf

    best = None
    starts = []
    for v in (inits or []):   # informed starts on the natural scale, lag last
        v = np.asarray(v, float)
        starts.append(np.r_[np.log(v[:-1]), v[-1]] if lag else np.log(v))
    for s in range(n_starts + len(starts)):
        if s < len(starts):
            r = least_squares(resid, np.clip(starts[s], lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=400, x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
            continue
        s = s - len(starts)
        xs = x0 if s == 0 else lo + rng.random(lo.size) * (hi - lo)
        if lag and s > 0:
            xs[-1] = t_lag_max * rng.uniform(0.5, 1.0)
        try:
            r = least_squares(resid, np.clip(xs, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=600, x_scale="jac")
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    g = design(best.x, tf)
    X = np.c_[np.ones_like(g), g]
    beta, *_ = np.linalg.lstsq(X, cf, rcond=None)
    th, t0 = unpack(best.x)

    def predict(tt):
        return beta[0] + beta[1] * f(tt - t0, *th)
    k = best.x.size + 2
    return {"name": name, "family": fam, "theta": th, "t0": t0, "b": beta[0], "M": beta[1],
            "k": k, "predict": predict, "cost": best.cost}


def metrics(y, yhat, t, tail_from=None):
    e = yhat - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    out = {"RMSE": rmse, "MAE": float(np.mean(np.abs(e))),
           "NRMSE": rmse / float(y.max() - y.min()),
           "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}
    ip, iph = np.argmax(y), np.argmax(yhat)
    out["peak_err"] = float(yhat[iph] - y[ip]); out["peak_time_err"] = float(t[iph] - t[ip])
    out["int_err"] = float(np.trapezoid(yhat, t) - np.trapezoid(y, t))
    if tail_from is not None:
        m = t >= tail_from
        out["tail_RMSE"] = float(np.sqrt(np.mean(e[m] ** 2)))
    return out


def aic_bic(rss, n, k):
    return n * np.log(rss / n) + 2 * k, n * np.log(rss / n) + k * np.log(n)
