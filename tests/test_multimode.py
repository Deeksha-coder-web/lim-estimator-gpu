import numpy as np
import pytest

from ferro.model import PUBLISHED, REDERIVED, Params, rhs
from ferro.multimode import Truncation, build, convective_branch, mm_jac, mm_rhs, ras

LORENZ_MODES = [("psi", 1, 1), ("theta", 1, 1), ("theta", 0, 2)]


@pytest.mark.parametrize("eps", [PUBLISHED, REDERIVED])
@pytest.mark.parametrize("M1,M3,k,r", [(20.0, 1.1, np.pi / np.sqrt(2), 8.0), (5.0, 2.0, 3.0, 15.0)])
def test_lorenz_subset_equals_three_mode_model(eps, M1, M3, k, r):
    tr = Truncation(1, 2, k=k, modes=LORENZ_MODES)
    L, Nt = build(tr, 10.0, r * ras(k, M1, M3), M1, M3, eps)
    q2 = k**2 + np.pi**2
    alpha, beta, gamma = np.sqrt(2) * q2 / (np.pi * k), np.sqrt(2) / (np.pi * r), -1 / (np.pi * r)
    scale = np.array([alpha, beta, gamma])
    p = Params(r=r, Pr=10.0, M1=M1, M3=M3, k=k, eps=eps).vector()
    rng = np.random.default_rng(3)
    for _ in range(5):
        y = rng.normal(size=3)
        dy = mm_rhs(scale * y, L, Nt) / scale / q2
        assert np.allclose(dy, rhs(y, p), rtol=1e-9, atol=1e-10)


def test_jacobian_finite_difference():
    tr = Truncation(2, 3)
    L, Nt = build(tr, 10.0, 8.0 * ras(tr.k, 20.0, 1.1), 20.0, 1.1, PUBLISHED)
    y = np.random.default_rng(0).normal(size=L.shape[0])
    h = 1e-6
    fd = np.column_stack([(mm_rhs(y + h * e, L, Nt) - mm_rhs(y - h * e, L, Nt)) / (2 * h)
                          for e in np.eye(len(y))])
    assert np.allclose(mm_jac(y, L, Nt), fd, atol=1e-5)


def test_full_truncation_keeps_onset_at_r_1():
    tr = Truncation(2, 4)
    for r, expect_stable in [(0.98, True), (1.02, False)]:
        L, _ = build(tr, 10.0, r * ras(tr.k, 20.0, 1.1), 20.0, 1.1, PUBLISHED)
        assert (np.max(np.linalg.eigvals(L).real) < 0) == expect_stable


def test_convective_branch_matches_lorenz_subset():
    tr = Truncation(1, 2, modes=LORENZ_MODES)
    br = convective_branch(tr, 10.0, 0.0, 1.1, PUBLISHED, [1.5, 5.0, 20.0, 24.5, 25.0])
    lam = [b[1] for b in br]
    assert lam[3] < 0 < lam[4]  # Lorenz Hopf at 24.7368


def test_sparse_kernels_match_dense():
    from ferro.multimode import assemble, build_parts, sp_jac, sp_rhs, to_sparse

    tr = Truncation(3, 6)
    L, Nt = assemble(build_parts(tr, 20.0, 1.1), 10.0, 8 * ras(tr.k, 20.0, 1.1), 20.0, PUBLISHED)
    S = to_sparse(Nt)
    y = np.random.default_rng(1).normal(size=L.shape[0])
    assert np.allclose(sp_rhs(y, L, *S), mm_rhs(y, L, Nt))
    assert np.allclose(sp_jac(y, L, *S), mm_jac(y, L, Nt))
