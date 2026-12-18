import numpy as np
import pytest

pytest.importorskip("sklearn")
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import exp_ml  # noqa: E402
import exp_p_ml as PM  # noqa: E402
from envirokinetish import kinetics as kn  # noqa: E402


def _nets(kind, n, seed):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        K, d = PM.gen(kind, rng); m = K.shape[0]
        A = kn.state_matrix(K, d); src = int(rng.integers(m)); m0 = np.eye(m)[src]
        z0 = kn.resolvent(A) @ m0
        cand = [v for v in range(m) if v != src and z0[v] > 1e-12 * z0.max()]
        if cand:
            out.append((K, d, A, m0, int(rng.choice(cand))))
    return out


def test_exact_rule_equals_refactorization_labels():
    for kind, seed in (("A", 1), ("B3", 2)):
        for x in _nets(kind, 60, seed):
            assert tuple(PM.exact_rule(*x)) == tuple(exp_ml.labels(*x))


def test_sherman_morrison_uses_R_ij():
    rng = np.random.default_rng(3)
    for _ in range(20):
        K, d = PM.gen("A", rng); n = K.shape[0]; A = kn.state_matrix(K, d); R = kn.resolvent(A)
        m0 = np.eye(n)[0]; z = R @ m0
        for i, j in kn.edge_list(K):
            delta = K[i, j]; u = np.zeros(n); u[j] += 1; u[i] -= 1
            dz = delta * z[i] * (R @ u) / (1.0 - delta * (R[i, j] - R[i, i]))
            K2 = K.copy(); K2[i, j] += delta
            z2 = kn.resolvent(kn.state_matrix(K2, d)) @ m0
            assert np.allclose(z + dz, z2, rtol=1e-9, atol=1e-12)


def test_tolerance_rule_default_is_sign_only():
    for x in _nets("B3", 40, 4):
        assert PM.analytic_rule(*x) == PM.analytic_rule(*x, tol=0.0)


def test_tolerance_rule_never_adds_flags():
    for x in _nets("A", 60, 5):
        a = PM.analytic_rule(*x); b = PM.analytic_rule(*x, tol=1e-12)
        assert b[0] <= a[0] and b[1] <= a[1]
