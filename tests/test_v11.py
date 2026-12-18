"""Tests added in v1.1: EIX audit regressions, RPKD, KinetiMotif-119, HyperMotif,
nonlinear safety, exact robust potentials, sparse large-graph routines, INCA."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from envirokinetish import eix, fuzzy, hypermotif as hm, kinetics as kn, largegraph as lg  # noqa: E402
from envirokinetish import nonlinear as nl, paradox, rpkd  # noqa: E402
from envirokinetish.decomposition import motif_decomposition  # noqa: E402


def model(seed=0, n=6, dens=0.5):
    return paradox.random_model(np.random.default_rng(seed), n, dens)


# ----------------------------------------------------------------- EIX audit
def test_eix_merges_repeated_changes():
    K, d, A = model(11)
    i, j = map(int, np.argwhere(K > 0)[0])
    m0 = np.ones(len(d)); W = np.c_[np.ones(len(d)), np.arange(len(d)) + 1.0]
    r1 = eix.explain(K, d, m0, W, [(i, j, 0.1), (i, j, 0.2)], motifs=False)
    r2 = eix.explain(K, d, m0, W, [(i, j, 0.3)], motifs=False)
    for a, b in zip(r1["metrics"], r2["metrics"]):
        assert abs(a["dJ"] - b["dJ"]) < 1e-10 * max(1, abs(a["J"]))
        assert a["completeness_error"] < 1e-10 * max(1, abs(a["J"]))
        assert len(a["attribution"]) == 1


def test_eix_rejects_infeasible_weakening():
    K, d, A = model(12)
    i, j = map(int, np.argwhere(K > 0)[0])
    with pytest.raises(ValueError):
        eix.explain(K, d, np.ones(len(d)), np.ones(len(d)), [(i, j, -2 * K[i, j] - 1)], motifs=False)


def test_eix_full_deletion_allowed_and_complete():
    K = np.array([[0., .5], [.2, 0.]])
    d = np.array([.1, .2])
    r = eix.explain(K, d, np.ones(2), np.ones(2), [(0, 1, -.5)])
    m = r["metrics"][0]
    assert m["completeness_error"] < 1e-10 * max(1, abs(m["J"]))
    assert m["motif_completeness_error"] < 1e-9 * max(1, abs(m["J"]))


def test_eix_removal_attribution_nonpositive_and_complete():
    K, d, A = model(14)
    m0 = np.ones(len(d)); W = np.c_[np.ones(len(d)), np.linspace(0, 1, len(d))]
    r = eix.explain(K, d, m0, W, [], removal=[(0, 0.05), (2, 0.02)])
    for m in r["metrics"]:
        assert all(v <= 1e-15 for v in m["attribution"].values())
        assert m["completeness_error"] < 1e-12 * max(1, abs(m["J"]))
    assert not r["paradox"]["P1_purification"] and not r["paradox"]["P3_risk_migration"]


def test_eix_metric_specific_potentials_in_render():
    K, d, A = model(15)
    n = len(d); m0 = np.ones(n); W = np.c_[np.ones(n), np.r_[np.zeros(n - 1), 1.0]]
    i, j = map(int, np.argwhere(K > 0)[0])
    r = eix.explain(K, d, m0, W, [(i, j, 0.2)], metric_names=["total", "receptor"])
    txt = eix.render(r)
    P1 = r["P"][:, 1]
    assert f"{P1[j]:.3g}" in txt


def test_eix_zero_baseline_metric_renders():
    K, d, A = model(16)
    n = len(d); m0 = np.r_[1.0, np.zeros(n - 1)]
    W = np.c_[np.ones(n), np.zeros(n)]
    i, j = map(int, np.argwhere(K > 0)[0])
    r = eix.explain(K, d, m0, W, [(i, j, 0.1)], motifs=False)
    txt = eix.render(r)
    assert "nan" not in txt.lower() and "inf" not in txt.lower()


def test_eix_trap_detection():
    K = np.array([[0, 1.0], [0.5, 0]]); d = np.array([0.0, 0.2])
    with pytest.raises(ValueError):
        eix.explain(K, d, np.ones(2), np.ones(2), [(1, 0, 0.0)], removal=[(1, -0.2)])


def test_shapley_with_removal_efficiency():
    K, d, A = model(17)
    e = [tuple(map(int, x)) for x in np.argwhere(K > 0)[:2]]
    ch = [(e[0][0], e[0][1], 0.2), (e[1][0], e[1][1], -0.5 * K[e[1]])]
    rm = [(1, 0.03)]
    m0 = np.ones(len(d)); w = np.ones(len(d))
    phi, nev = eix.shapley_exact(K, d, m0, w, ch, rm)
    r = eix.explain(K, d, m0, w, ch, removal=rm, motifs=False)
    assert abs(phi.sum() - r["metrics"][0]["dJ"]) < 1e-10
    assert nev == 8


def test_peak_flag_option():
    K, d, A = model(18)
    i, j = map(int, np.argwhere(K > 0)[0])
    r = eix.explain(K, d, np.ones(len(d)), np.ones(len(d)), [(i, j, 0.3)], motifs=False,
                    t_peak=np.linspace(0, 200, 400))
    assert "P4_peak_persistence" in r["paradox"]


# ----------------------------------------------------------------- RPKD
@pytest.mark.parametrize("seed", range(5))
def test_rpkd_exact_preserves_risk_potential_and_signs(seed):
    K, d, A = model(100 + seed, n=8)
    n = 8; rng = np.random.default_rng(seed)
    m0 = rng.random(n); W = np.c_[np.ones(n), rng.random(n)]
    keep = [0, 1, 2, 5]
    red = rpkd.schur_distill(A, m0, W, keep)
    Ar = red["A_red"]
    assert kn.is_metzler(Ar) and kn.is_stable(Ar)
    assert np.all(Ar.sum(0) <= 1e-12)
    R = kn.resolvent(A); P = R.T @ W; z = R @ m0
    Rr = kn.resolvent(Ar)
    assert np.allclose(Rr.T @ red["W_red"], P[keep], rtol=1e-9, atol=1e-12)
    assert np.allclose(Rr @ red["m_red"], z[keep], rtol=1e-9, atol=1e-12)
    J_full = W.T @ z; J_red = red["W_red"].T @ Rr @ red["m_red"] + red["J0"]
    assert np.allclose(J_full, J_red, rtol=1e-10)
    # finite intervention on an edge between retained compartments
    Kr, dr = rpkd.reduced_rates(Ar)
    for (a, b) in [(0, 1), (2, 5), (5, 0)]:
        ia, ib = keep.index(a), keep.index(b)
        delta = 0.3
        K2 = K.copy(); K2[a, b] += delta
        dJ_full = W.T @ (kn.resolvent(kn.state_matrix(K2, d)) @ m0) - J_full
        Kr2 = Kr.copy(); Kr2[ia, ib] += delta
        dJ_red = red["W_red"].T @ (kn.resolvent(kn.state_matrix(Kr2, dr)) @ red["m_red"]) + red["J0"] - J_red
        assert np.allclose(dJ_full, dJ_red, rtol=1e-8, atol=1e-12)


def test_rpkd_L_bounds_contain_truth():
    rng = np.random.default_rng(3)
    M, _ = lg.watershed(60, rng)
    n = M.n; m0 = np.zeros(n); m0[5 * 59] = 1.0
    W = np.zeros((n, 2)); W[3, 0] = 1.0; W[0::5, 1] = 1.0
    M.factor(); J = W.T @ M.z(m0)
    for L in (5, 50, 500):
        o = rpkd.rpkd_L_certificate_tight(M.A, m0, W, [0, 3, 5 * 59], L)
        assert np.all(o["J_low"] <= J * (1 + 1e-9)) and np.all(o["J_hi"] >= J * (1 - 1e-9))


def test_rpkd_M_exact_integrated_and_stable():
    for seed in range(5):
        K, d, A = model(300 + seed, n=12)
        rng = np.random.default_rng(seed); m0 = rng.random(12); W = np.c_[np.ones(12), rng.random(12)]
        for k in (1, 2):
            o = rpkd.dynamic_distill(A, m0, W, [0, 1, 2], k)
            J = W.T @ kn.resolvent(A) @ m0
            assert np.allclose(o["W_r"].T @ np.linalg.solve(-o["A_r"], o["m_r"]), J, rtol=1e-8)
            assert np.max(np.linalg.eigvals(o["A_r"]).real) < 0 and o["lyap_max_eig"] < 0


def test_rpkd_rejects_trap():
    K = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, 0]]); d = np.array([0.0, 0.0, 0.1])
    A = kn.state_matrix(K, d)
    with pytest.raises(Exception):
        rpkd.schur_distill(A, np.ones(3), np.ones(3), [2])


def test_eix_answers_complete():
    K, d, A = model(19, n=6)
    i, j = map(int, np.argwhere(K > 0)[0])
    r = eix.explain(K, d, np.ones(6), np.c_[np.ones(6), np.arange(6.0)], [(i, j, 0.2)], removal=[(1, 0.05)])
    a = eix.answers(r)
    assert a["verdict"] in ("safe", "harmful", "paradoxical", "no effect")
    assert a["verifiable"]["mass balance of fate"] < 1e-10
    assert a["verifiable"]["attribution completeness (max rel.)"] < 1e-10


# ----------------------------------------------------------------- KinetiMotif-119 / HyperMotif
def test_km119_size():
    t = hm.km119_index()
    assert len(t) == 119
    from collections import Counter
    c = Counter(v["nodes"] for v in t.values())
    assert c[2] == 2 and c[3] == 8 and c[4] == 109
    assert sum(1 for v in t.values() if v["alias"]) == 20


@pytest.mark.parametrize("seed", range(4))
def test_km119_and_hypermotif_exact(seed):
    K, d, A = model(200 + seed, n=7, dens=0.35)
    n = 7; m0 = np.r_[1.0, np.zeros(n - 1)]; w = np.r_[np.zeros(n - 1), 1.0]
    dec = hm.decompose_km119(A, m0, w)
    assert abs(dec["residual"]) < 1e-11 * max(1, dec["J"])
    old = motif_decomposition(A, m0, w)
    assert abs(old["big"] - dec["big"]) < 1e-12 * max(1, dec["J"])
    H = hm.hypermotif(A, m0, w, dec)
    assert abs(H["residual"]) < 1e-10 * max(1, dec["J"])
    assert abs(H["chain_total_residual"]) < 1e-10 * max(1, dec["J"])


def test_sparse_km119_matches_dense():
    rng = np.random.default_rng(5)
    M, _ = lg.watershed(6, rng)
    n = M.n; m0 = np.zeros(n); m0[25] = 1.0; w = np.zeros(n); w[3] = 1.0
    M.factor()
    ds = M.km119(m0, w)
    dd = hm.decompose_km119(M.A.toarray(), m0, w)
    assert abs(ds["J"] - dd["J"]) < 1e-12 * ds["J"]
    assert abs(ds["big"] - dd["big"]) < 1e-10 * ds["J"]
    Hs = M.hypermotif(m0, w, ds)
    assert abs(Hs["residual"]) < 1e-9 * ds["J"] and abs(Hs["chain_total_residual"]) < 1e-9 * ds["J"]


def test_adaptive_dictionary_covers():
    items = [{"a": 1.0, "b": 0.1}, {"a": -0.5, "c": 0.5}]
    ch, cov = hm.adaptive_dictionary(items, eps=0.1)
    assert cov >= 0.9 and ch[0] == "a"


# ----------------------------------------------------------------- nonlinear
def test_nonlinear_adjoint_matches_finite_difference():
    rng = np.random.default_rng(7)
    M = nl.random_coop(rng, n=4)
    m0 = np.r_[1.0, 0, 0, 0]; w = np.ones(4); T = 400.0
    J, ge, gd, lam0 = nl.adjoint_gradient(M, m0, w, T)
    (i, j), g = next(iter(ge.items()))
    h = 1e-5 * M.K[i, j]
    Mp = M.copy(); Mp.K[i, j] += h
    Mm = M.copy(); Mm.K[i, j] -= h
    fd = (nl.risk_nl(Mp, m0, w, T)[0] - nl.risk_nl(Mm, m0, w, T)[0]) / (2 * h)
    assert abs(fd - g) < 1e-4 * max(abs(fd), 1e-6) + 1e-7


def test_nonlinear_linear_limit_potential():
    K, d, A = model(31, n=4)
    M = nl.CoopModel(K, d)
    w = np.ones(4); m0 = np.r_[1.0, 0, 0, 0]
    T = 50.0 / min(abs(np.linalg.eigvals(A).real))
    _, _, _, lam0 = nl.adjoint_gradient(M, m0, w, T)
    P = kn.resolvent(A).T @ w
    assert np.allclose(lam0, P, rtol=1e-4)


def test_nonlinear_kamke_removal_safety():
    rng = np.random.default_rng(9)
    for _ in range(3):
        M = nl.random_coop(rng, n=4)
        M2 = M.copy(); M2.d = M2.d + 0.02
        m0 = np.r_[1.0, 0.5, 0, 0]
        s1 = nl.simulate_nl(M, m0, 300.0); s2 = nl.simulate_nl(M2, m0, 300.0)
        assert np.all(s2.y[:4] <= s1.y[:4] + 1e-8)


# ----------------------------------------------------------------- exact robust potentials
def test_exact_potential_bounds_are_attained_and_enclose():
    K, d, A = model(41, n=5)
    n = 5; w = np.r_[np.zeros(n - 1), 1.0]
    K_lo, K_hi = 0.8 * K, 1.2 * K; d_lo, d_hi = 0.8 * d, 1.2 * d
    lo, hi = fuzzy.exact_potential_bounds(K_lo, K_hi, d_lo, d_hi, w)
    rng = np.random.default_rng(0)
    for _ in range(300):
        Kp = K_lo + rng.random(K.shape) * (K_hi - K_lo); dp = d_lo + rng.random(n) * (d_hi - d_lo)
        P = kn.risk_potential(kn.state_matrix(Kp, dp), w).reshape(n, -1)
        assert np.all(P[:, 0] >= lo[:, 0] * (1 - 1e-9) - 1e-14) and np.all(P[:, 0] <= hi[:, 0] * (1 + 1e-9) + 1e-14)
    # brute-force vertices on a small box (only 3 uncertain parameters)
    K_lo2, K_hi2, d_lo2, d_hi2 = K.copy(), K.copy(), d.copy(), d.copy()
    idx = list(zip(*np.nonzero(K)))[:3]
    for (a, b) in idx:
        K_lo2[a, b] *= 0.5; K_hi2[a, b] *= 1.5
    lo2, hi2 = fuzzy.exact_potential_bounds(K_lo2, K_hi2, d_lo2, d_hi2, w)
    import itertools
    best_hi = np.full(n, -np.inf); best_lo = np.full(n, np.inf)
    for bits in itertools.product([0, 1], repeat=3):
        Kp = K.copy()
        for bb, (a, b) in zip(bits, idx):
            Kp[a, b] = K_hi2[a, b] if bb else K_lo2[a, b]
        P = kn.risk_potential(kn.state_matrix(Kp, d), w).reshape(-1)
        best_hi = np.maximum(best_hi, P); best_lo = np.minimum(best_lo, P)
    assert np.allclose(hi2[:, 0], best_hi, rtol=1e-10) and np.allclose(lo2[:, 0], best_lo, rtol=1e-10)


# ----------------------------------------------------------------- sparse large graph
def test_sparse_gradients_and_sherman_morrison():
    rng = np.random.default_rng(1)
    M = lg.random_geometric(400, rng)
    M.factor()
    n = M.n; m0 = np.zeros(n); m0[0] = 1.0; W = np.c_[np.ones(n), rng.random(n)]
    z = M.z(m0); P = M.P(W)
    G = M.edge_gradients(z, P)
    for e in rng.choice(len(M.k), 5, replace=False):
        dJ, den = M.finite_edge_change(e, 0.1 * M.k[e], z, P)
        M2 = M.rebuilt(e, 0.1 * M.k[e]); M2.factor()
        J2 = W.T @ M2.z(m0)
        assert np.allclose(W.T @ z + dJ, J2, rtol=1e-8)
        h = 1e-3 * M.k[e]
        M3 = M.rebuilt(e, h); M3.factor(); M4 = M.rebuilt(e, -h); M4.factor()
        fd = (W.T @ M3.z(m0) - W.T @ M4.z(m0)) / (2 * h)
        assert np.allclose(fd, G[e], rtol=1e-4, atol=1e-8 * np.abs(W.T @ z).max())


# ----------------------------------------------------------------- INCA
def test_inca_cwinca_run():
    from envirokinetish.inca import CWINCA, INCA
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12)); y = (X[:, 0] + 0.5 * X[:, 3] > 0).astype(int)
    s = INCA(seed=0).fit(X, y); c = CWINCA(seed=0).fit(X, y)
    assert 0 in s.support_[:3]
    assert len(c.support_) >= 2
