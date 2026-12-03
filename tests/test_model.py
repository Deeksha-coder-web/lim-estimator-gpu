import numpy as np
import pytest
import sympy as sp

from ferro import galerkin as G
from ferro.dynamics import integrate, lyapunov_spectrum
from ferro.model import (
    PUBLISHED,
    REDERIVED,
    M13,
    Params,
    V1_factor,
    eigenvalues,
    fixed_points,
    hopf_r,
    is_stable,
    jac,
    lorenz_hopf,
    rhs,
)

LORENZ = dict(Pr=10.0, M1=0.0, V=0.0, k=np.pi / np.sqrt(2))


@pytest.fixture(scope="module")
def derived():
    return G.derive("constant")


# --- Galerkin derivation -----------------------------------------------------


def test_stationary_rayleigh_matches_finlayson(derived):
    odes, _, a = derived
    k, M1, M3, pi = G.k, G.M1, G.M3, sp.pi
    finlayson = (k**2 + pi**2) ** 3 * (k**2 * M3 + pi**2) / (k**2 * (k**2 * (1 + M1) * M3 + pi**2))
    assert sp.simplify(G.stationary_rayleigh(odes, a) - finlayson) == 0


def test_slaved_magnetic_modes(derived):
    _, slaved, a = derived
    a2, a3, a4, a5 = a[1], a[2], a[3], a[4]
    assert sp.simplify(slaved[a4] + sp.pi * a2 / (G.M3 * G.k**2 + sp.pi**2)) == 0
    assert sp.simplify(slaved[a5] + a3 / (2 * sp.pi)) == 0


@pytest.mark.parametrize("M1,M3,kk,r", [(20.0, 1.1, np.pi / np.sqrt(2), 8.0), (5.0, 2.0, 3.0, 15.0)])
def test_derived_odes_equal_model_rederived(derived, M1, M3, kk, r):
    """Galerkin amplitude ODEs, mapped to (A, B, C), equal the eps = -1 model."""
    odes, _, a = derived
    a1, a2, a3 = a[:3]
    q2 = kk**2 + np.pi**2
    Ras = float(G.stationary_rayleigh(odes, a).subs({G.k: kk, G.M1: M1, G.M3: M3}))
    subs = {G.k: kk, G.M1: M1, G.M3: M3, G.P: 10.0, G.Ra: r * Ras}
    f = sp.lambdify((a1, a2, a3), [odes[n].subs(subs) for n in ("a1", "a2", "a3")])
    # a1 = alpha A, a2 = beta B, a3 = gamma C, tau = q^2 t
    alpha, beta, gamma = np.sqrt(2) * q2 / (np.pi * kk), np.sqrt(2) / (np.pi * r), -1 / (np.pi * r)
    p = Params(r=r, Pr=10.0, M1=M1, M3=M3, k=kk, eps=REDERIVED)
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.normal(size=3)
        da = np.array(f(alpha * y[0], beta * y[1], gamma * y[2]))
        dy = da / np.array([alpha, beta, gamma]) / q2
        assert np.allclose(dy, rhs(y, p.vector()), rtol=1e-10, atol=1e-12)


def test_variable_viscosity_factor():
    odes, _, a = G.derive("variable", order=2)
    kk, VV = 2.1, 0.37
    lin = sp.expand(odes["a1"]).coeff(a[0])
    # M3 cancels analytically; substitute a value so the float conversion succeeds.
    V1 = float((-lin / (G.P * (G.k**2 + sp.pi**2))).subs({G.k: kk, G.V: VV, G.P: 1, G.M3: 1.3}))
    assert V1 == pytest.approx(V1_factor(VV, kk), rel=1e-12)


# --- Canonical model ---------------------------------------------------------


@pytest.mark.parametrize("eps", [PUBLISHED, REDERIVED])
def test_lorenz_limit(eps):
    p = Params(r=28.0, eps=eps, **LORENZ)
    assert p.b == pytest.approx(8 / 3)
    y = np.array([1.3, -0.4, 20.0])
    s, r, b = 10.0, 28.0, 8 / 3
    lorenz = [s * (y[1] - y[0]), r * y[0] - y[1] - y[0] * y[2], y[0] * y[1] - b * y[2]]
    assert np.allclose(rhs(y, p.vector()), lorenz)


def test_variable_viscosity_acts_as_prandtl_rescaling():
    p = Params(V=0.4, Pr=10.0)
    assert p.sigma == pytest.approx(10.0 * V1_factor(0.4, p.k))
    assert Params(V=0.0).sigma == 10.0


def test_m13_bounded_by_pi():
    for M1 in [0.1, 1, 10, 1e3, 1e6]:
        for M3 in [0.5, 1.1, 5]:
            assert 0 <= M13(M1, M3, np.pi / np.sqrt(2)) < np.pi


@pytest.mark.parametrize("eps", [PUBLISHED, REDERIVED])
@pytest.mark.parametrize("r", [0.5, 1.5, 8.0, 30.0])
def test_fixed_points_are_equilibria(eps, r):
    p = Params(r=r, eps=eps)
    pts = fixed_points(p)
    assert np.allclose(pts[0], 0)
    assert len(pts) == (1 if r < 1 else 3)
    for y in pts:
        assert np.allclose(rhs(y, p.vector()), 0, atol=1e-9)


def test_jacobian_matches_finite_differences():
    p = Params(r=12.0, eps=PUBLISHED).vector()
    y = np.array([0.7, -1.2, 3.3])
    h = 1e-6
    fd = np.column_stack(
        [(rhs(y + h * e, p) - rhs(y - h * e, p)) / (2 * h) for e in np.eye(3)]
    )
    assert np.allclose(jac(y, p), fd, atol=1e-6)


def test_conduction_state_onset_at_r_equal_1():
    for eps in (PUBLISHED, REDERIVED):
        assert is_stable(np.zeros(3), Params(r=0.99, eps=eps))
        assert not is_stable(np.zeros(3), Params(r=1.01, eps=eps))


def test_lorenz_hopf_value():
    assert hopf_r(Params(**LORENZ)) == pytest.approx([lorenz_hopf(10.0, 8 / 3)], abs=1e-6)
    assert lorenz_hopf(10.0, 8 / 3) == pytest.approx(24.7368, abs=1e-4)


def test_published_sign_reproduces_laroze_fig2():
    """Laroze et al. (2013) Fig. 2 / text: r_c ~ 9.1 for M1 = 20, M3 = 1.1, P = 10."""
    (rc,) = hopf_r(Params(eps=PUBLISHED))
    assert rc == pytest.approx(9.1, abs=0.15)


# --- Dynamics ----------------------------------------------------------------


def test_lorenz_lyapunov_spectrum():
    p = Params(r=28.0, **LORENZ).vector()
    lam = lyapunov_spectrum(np.array([1.0, 1.0, 1.0]), p, 0.01, 20_000, 300_000, 10)
    assert lam[0] == pytest.approx(0.9056, abs=0.03)
    assert abs(lam[1]) < 0.02
    assert lam.sum() == pytest.approx(-(10 + 1 + 8 / 3), abs=1e-3)


def test_lorenz_window_coexistence():
    """r = 24.5: C+ is linearly stable yet the chaotic attractor persists."""
    p = Params(r=24.5, **LORENZ)
    c_plus = [y for y in fixed_points(p) if y[0] > 0][0]
    assert is_stable(c_plus, p)
    traj = integrate(np.array([0.1, 0.1, 0.1]), p.vector(), 0.01, 200_000, 100)
    tail = traj[-500:]
    dist = np.min(np.linalg.norm(tail - c_plus, axis=1))
    dist_minus = np.min(np.linalg.norm(tail + c_plus * [1, 1, -1], axis=1))
    assert min(dist, dist_minus) > 1.0  # never settles on C+ or C-
    lam = lyapunov_spectrum(np.array([0.1, 0.1, 0.1]), p.vector(), 0.01, 20_000, 300_000, 10)
    assert lam[0] > 0.5


def test_largest_lyapunov_single_vector_matches_spectrum():
    from ferro.dynamics import largest_lyapunov

    p = Params(r=28.0, **LORENZ).vector()
    lam = largest_lyapunov(np.array([1.0, 1.0, 1.0]), p, 0.01, 20_000, 300_000, 10)
    assert lam == pytest.approx(0.9056, abs=0.03)


def test_printed_laroze_eq6_gives_published_sign():
    """Galerkin of Laroze eq. (6) *as printed* yields eps = +1; the curl of their own
    force Sigma (eq. 2) yields eps = -1 (see test_derived_odes_equal_model_rederived)."""
    odes, _, a = G.derive("constant", nl_magnetic_sign=-1)
    kk, M1, M3, r = np.pi / np.sqrt(2), 20.0, 1.1, 8.0
    q2 = kk**2 + np.pi**2
    Ras = float(G.stationary_rayleigh(odes, a).subs({G.k: kk, G.M1: M1, G.M3: M3}))
    subs = {G.k: kk, G.M1: M1, G.M3: M3, G.P: 10.0, G.Ra: r * Ras}
    f = sp.lambdify(a[:3], [odes[n].subs(subs) for n in ("a1", "a2", "a3")])
    alpha, beta, gamma = np.sqrt(2) * q2 / (np.pi * kk), np.sqrt(2) / (np.pi * r), -1 / (np.pi * r)
    y = np.array([0.7, -1.3, 2.2])
    dy = np.array(f(alpha * y[0], beta * y[1], gamma * y[2])) / np.array([alpha, beta, gamma]) / q2
    assert np.allclose(dy, rhs(y, Params(r=r, eps=PUBLISHED).vector()))


def test_lorenz_upo_branch_ends_at_homoclinic():
    from ferro.continuation import continue_upo, homoclinic_estimate

    br = continue_upo(Params(**LORENZ), T_max=6.0, h_max=10.0, max_points=400)
    assert br[0].r == pytest.approx(lorenz_hopf(10.0, 8 / 3), abs=1e-2)
    assert all(np.sort(np.abs(b.multipliers))[-1] > 1 for b in br[5:])  # saddle-type UPO
    r_hom, lam = homoclinic_estimate(br)
    assert r_hom == pytest.approx(13.926, abs=0.03)
    assert lam == pytest.approx(8 / 3, abs=0.2)  # weak stable eigenvalue of the origin
