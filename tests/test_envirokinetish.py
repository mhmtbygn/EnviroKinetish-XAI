"""Unit tests (pytest).  Run:  python -m pytest -q tests"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from envirokinetish import decomposition as dc  # noqa: E402
from envirokinetish import eix, features, fuzzy, identifiability, kinetics as kn, memory, motifs, paradox  # noqa: E402


def model(seed=0, n=5, dens=0.5):
    rng = np.random.default_rng(seed)
    return paradox.random_model(rng, n, dens)


def test_metzler_mass_balance_positivity():
    K, d, A = model(1)
    assert kn.is_metzler(A)
    assert np.allclose(A.sum(0), -d)
    t = np.linspace(0, 50, 501)
    m0 = np.r_[1.0, np.zeros(A.shape[0] - 1)]
    M = kn.simulate(A, m0, t)
    assert M.min() > -1e-12
    assert kn.mass_balance_error(A, m0, t, M) < 1e-3


def test_stability_and_resolvent_nonnegative():
    K, d, A = model(2)
    assert kn.is_stable(A)
    assert np.all(kn.resolvent(A) >= -1e-12)


def test_edge_sensitivity_vs_finite_difference():
    K, d, A = model(3)
    n = A.shape[0]
    m0 = np.ones(n); w = np.arange(1, n + 1, dtype=float)
    S, E = kn.edge_sensitivity(A, m0, w)
    for k, (i, j) in enumerate(E[:10]):
        h = 1e-6
        K2 = K.copy(); K2[i, j] += h
        fd = (kn.risk(kn.state_matrix(K2, d), m0, w) - kn.risk(A, m0, w)) / h
        assert abs(fd - S[k, 0]) < 1e-4 * max(1, abs(fd))


def test_sherman_morrison_and_woodbury_exact():
    K, d, A = model(4)
    n = A.shape[0]
    m0 = np.ones(n); w = np.ones(n)
    i, j = kn.edge_list(K)[0]
    for de in (0.3, -0.5 * K[i, j]):
        K2 = K.copy(); K2[i, j] += de
        direct = kn.risk(kn.state_matrix(K2, d), m0, w) - kn.risk(A, m0, w)
        sm, den = kn.finite_edge_change(A, m0, w, i, j, de)
        assert abs(sm - direct) < 1e-9 * max(1, abs(direct))
        assert den > 0
    E = kn.edge_list(K)[:3]
    ch = [(a, b, 0.2) for a, b in E]
    K2 = K.copy()
    for a, b, de in ch:
        K2[a, b] += de
    direct = kn.risk(kn.state_matrix(K2, d), m0, w) - kn.risk(A, m0, w)
    wb, _ = kn.woodbury_change(A, m0, w, ch)
    assert abs(wb - direct) < 1e-9 * max(1, abs(direct))


def test_exact_attribution_complete():
    K, d, A = model(5)
    n = A.shape[0]; m0 = np.ones(n); w = np.ones(n)
    ch = [(a, b, 0.1) for a, b in kn.edge_list(K)[:4]]
    K2 = K.copy()
    for a, b, de in ch:
        K2[a, b] += de
    Ap = kn.state_matrix(K2, d)
    dJ = kn.risk(Ap, m0, w) - kn.risk(A, m0, w)
    for sch in ("forward", "reverse", "symmetric"):
        att = kn.exact_attribution(A, Ap, m0, w, ch, scheme=sch)
        assert abs(sum(att.values()) - dJ) < 1e-10 * max(1, abs(dJ))


def test_pure_removal_safety():
    K, d, A = model(6)
    n = A.shape[0]
    t = np.linspace(0, 30, 301)
    assert kn.pure_removal_check(A, np.full(n, 0.1), np.ones(n), t) <= 1e-12


def test_motif_dictionary():
    assert len(motifs.MOTIFS) == 32
    assert motifs.duplicates() == {}
    for mid, (name, lab) in motifs.validate_triads().items():
        assert name == lab
    assert len(motifs.enumerate_classes(2)) == 2
    assert len(motifs.enumerate_classes(3)) == 13
    assert len(motifs.enumerate_classes(4)) == 199


def test_realizability_criterion_matches_bruteforce():
    for n in (2, 3, 4):
        for code in motifs.enumerate_classes(n):
            _, e = motifs.decode(code)
            assert motifs.walk_realizable_bruteforce(e, n) == motifs.walk_realizable_condensation(e, n)


def test_decomposition_complete_and_matches_enumeration():
    K, d, A = model(7, n=5, dens=0.45)
    n = A.shape[0]
    m0 = np.r_[1.0, np.zeros(n - 1)]; w = np.ones(n)
    D = dc.motif_decomposition(A, m0, w)
    assert abs(D["residual"]) < 1e-10 * D["J"]
    assert all(v >= -1e-15 for v in D["motif"].values())
    W = dc.enumerate_walks(A, m0, w, 9)
    bound, exact, gam = dc.tail_bound(A, m0, w, 9)
    assert exact <= bound + 1e-15
    for mid, val in D["motif"].items():
        assert W.get(mid, 0.0) <= val + 1e-12


def test_permutation_invariance():
    K, d, A = model(8)
    n = A.shape[0]
    m0 = np.r_[1.0, np.zeros(n - 1)]; w = np.linspace(1, 2, n)
    p = np.random.default_rng(0).permutation(n)
    Kp = K[np.ix_(p, p)]; dp = d[p]
    D1 = dc.motif_decomposition(A, m0, w)
    D2 = dc.motif_decomposition(kn.state_matrix(Kp, dp), m0[p], w[p])
    for k in set(D1["motif"]) | set(D2["motif"]):
        assert abs(D1["motif"].get(k, 0) - D2["motif"].get(k, 0)) < 1e-12 * D1["J"]
    t = np.linspace(0, 10, 21)
    f1, m1, _ = features.extract(K, d, m0, w, t, interactions=False)
    f2, m2, _ = features.extract(Kp, dp, m0[p], w[p], t, interactions=False)
    assert np.array_equal(m1, m2)
    assert np.allclose(f1[m1], f2[m2], rtol=1e-8, atol=1e-12)


def test_unrealizable_motifs_zero():
    K, d, A = model(9, n=6, dens=0.5)
    n = A.shape[0]
    D = dc.motif_decomposition(A, np.ones(n), np.ones(n))
    for mid in ("M03", "M04", "M08", "M11", "M12", "M17", "M18", "M20", "M21", "M26", "M30", "M31"):
        assert D["motif"].get(mid, 0.0) == 0.0


def test_feature_dimensions_and_missing_mask():
    K, d, A = model(10, n=4)
    n = A.shape[0]
    f, mask, _ = features.extract(K, d, np.ones(n), np.ones(n), np.linspace(0, 5, 11))
    assert f.size == 1008 and mask.size == 1008
    assert np.isnan(f[~mask]).all()
    assert len(features.names()) == 1008


def test_two_compartment_formulas():
    a, b, d1, d2 = 0.7, 0.4, 0.3, 0.05
    D, E, T, dE, dT = paradox.two_compartment(a, b, d1, d2)
    K = np.array([[0, a], [b, 0]]); d = np.array([d1, d2])
    A = kn.state_matrix(K, d)
    z = kn.resolvent(A) @ np.array([0, 1.0])
    assert np.isclose(z[0], E) and np.isclose(z.sum(), T)
    assert dT < 0 and dE > 0  # d1 > d2 => purification paradox under increased release


def test_sign_nonidentifiability_universal():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b, d1, d2 = 10 ** rng.uniform(-2, 1, 4)
        u, v, z = a + d1, b + d2, a * b
        cls = identifiability.equivalence_class_2c(u, v, z, 401)
        assert cls["dT_db"].min() < 0 < cls["dT_db"].max()
        assert np.all(cls["dE_db"] >= -1e-10 * np.abs(cls["dE_db"]).max())
        assert np.ndim(cls["E"]) == 0  # observed persistence is a class invariant


def test_memory_kernel_positive_and_exact():
    K, d, A = model(11, n=5)
    H = memory.memory_kernel(A, [0, 1], np.linspace(0, 10, 11))
    assert H.min() >= -1e-12
    assert memory.laplace_check(A, [0, 1], np.ones(5), np.logspace(-3, 3, 13)) < 1e-10


def test_fuzzy_outer_contains_inner():
    for seed in range(12, 60):
        K, d, A = model(seed, n=4)
        n = A.shape[0]
        fK = {(i, j): fuzzy.IT2TFN(K[i, j], 0.1, 0.05) for i, j in kn.edge_list(K)}
        fd = {i: fuzzy.IT2TFN(d[i], 0.1, 0.05) for i in range(n) if d[i] > 0}
        box = fuzzy.alpha_box(K, d, fK, fd, 0.0)
        W = np.eye(n)[:, :2]
        ob = fuzzy.outer_bounds(*box, W)
        if ob is not None:
            break
    assert ob is not None
    gmin, gmax = fuzzy.inner_bounds(*box, W, np.random.default_rng(0), n_samples=50)
    assert np.all(ob["g_lo"] <= gmin + 1e-10) and np.all(ob["g_hi"] >= gmax - 1e-10)


def test_eix_completeness_and_shapley_efficiency():
    K, d, A = model(13, n=5)
    n = A.shape[0]
    m0 = np.ones(n); W = np.c_[np.ones(n), np.arange(n)]
    ch = [(a, b, 0.2) for a, b in kn.edge_list(K)[:3]]
    rep = eix.explain(K, d, m0, W, ch)
    for m in rep["metrics"]:
        assert m["completeness_error"] < 1e-10 * max(1, abs(m["J"]))
        assert m["motif_completeness_error"] < 1e-9 * max(1, abs(m["J"]))
    phi, _ = eix.shapley_exact(K, d, m0, W[:, 0], ch)
    assert abs(phi.sum() - rep["metrics"][0]["dJ"]) < 1e-10 * max(1, abs(rep["metrics"][0]["J"]))
    assert isinstance(eix.render(rep), str)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        kn.state_matrix(np.array([[0, -1.0], [1, 0]]), np.zeros(2))
    with pytest.raises(ValueError):
        kn.state_matrix(np.array([[1.0, 0], [0, 0]]), np.zeros(2))


def test_seed_reproducibility():
    a = paradox.random_model(np.random.default_rng(42), 6, 0.4)[0]
    b = paradox.random_model(np.random.default_rng(42), 6, 0.4)[0]
    assert np.array_equal(a, b)
