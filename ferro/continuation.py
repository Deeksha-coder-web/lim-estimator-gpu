"""Shooting continuation of the periodic orbits born at the Hopf point of C+.

In the Lorenz-type models the Hopf bifurcation of the convective states is
subcritical: an unstable periodic orbit (UPO) exists for r_hom < r < r_H, and its
stable manifold bounds the basin of C+ there. The branch ends at a homoclinic
orbit, where T -> infinity.

Pseudo-arclength shooting with unknowns u = (x0, T, r). Equations:
    phi_T(x0; r) - x0 = 0          (3, periodicity)
    (x0 - x_prev) . f(x_prev) = 0  (1, phase condition)
    tangent . (u - u_pred) = 0     (1, arclength)
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .model import Params, convective_point, eigenvalues, hopf_r, jac, rhs


@njit(cache=True)
def flow_monodromy(x0, p, T, n):
    """Flow phi_T(x0) and monodromy dphi/dx0 with n fixed RK4 steps."""
    dt = T / n
    y = x0.copy()
    W = np.eye(3)
    for _ in range(n):
        k1y = rhs(y, p)
        k1w = jac(y, p) @ W
        y2 = y + 0.5 * dt * k1y
        k2y = rhs(y2, p)
        k2w = jac(y2, p) @ (W + 0.5 * dt * k1w)
        y3 = y + 0.5 * dt * k2y
        k3y = rhs(y3, p)
        k3w = jac(y3, p) @ (W + 0.5 * dt * k2w)
        y4 = y + dt * k3y
        k4y = rhs(y4, p)
        k4w = jac(y4, p) @ (W + dt * k3w)
        y = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        W = W + dt / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return y, W


@dataclass
class OrbitPoint:
    T: float
    r: float
    x0: np.ndarray
    multipliers: np.ndarray
    amplitude: float  # max |A| along the orbit


def _steps(T, dt_max=1e-3):
    return max(2000, int(np.ceil(T / dt_max)))


def _residual_jac(u, base: Params, x_ref, f_ref, tangent, u_pred):
    """Residual and Jacobian of the 5x5 pseudo-arclength shooting system."""
    x0, T, r = u[:3], u[3], u[4]
    n = _steps(T)
    phi, M = flow_monodromy(x0, base.with_(r=r).vector(), T, n)
    h = 1e-6 * max(1.0, abs(r))
    phi_p, _ = flow_monodromy(x0, base.with_(r=r + h).vector(), T, n)
    phi_m, _ = flow_monodromy(x0, base.with_(r=r - h).vector(), T, n)
    F = np.concatenate([phi - x0, [(x0 - x_ref) @ f_ref], [tangent @ (u - u_pred)]])
    J = np.zeros((5, 5))
    J[:3, :3] = M - np.eye(3)
    J[:3, 3] = rhs(phi, base.with_(r=r).vector())
    J[:3, 4] = (phi_p - phi_m) / (2 * h)
    J[3, :3] = f_ref
    J[4] = tangent
    return F, J, M


def _correct(u_pred, base, x_ref, f_ref, tangent, tol=1e-9, maxit=12):
    u = u_pred.copy()
    for it in range(maxit):
        F, J, M = _residual_jac(u, base, x_ref, f_ref, tangent, u_pred)
        du = np.linalg.solve(J, -F)
        u = u + du
        if np.linalg.norm(du) < tol * (1 + np.linalg.norm(u)):
            F, _, M = _residual_jac(u, base, x_ref, f_ref, tangent, u_pred)
            if np.linalg.norm(F[:4]) < 1e-7:
                return u, M, it + 1
    raise RuntimeError("corrector did not converge")


def continue_upo(base: Params, T_max=40.0, h0=0.05, h_max=2.0, max_points=2000, r_hopf=None):
    """Trace the UPO branch from the Hopf point of C+ by pseudo-arclength shooting.

    Unknowns u = (x0, T, r). The first step branches off the Hopf point along the
    critical eigenvector (the equilibrium itself is a trivial 'periodic' solution,
    which the arclength constraint excludes). Stops when T > T_max.
    """
    if r_hopf is None:
        hs = hopf_r(base)
        if not hs:
            raise ValueError("no Hopf point of the convective state for these parameters")
        r_hopf = hs[0]
    pH = base.with_(r=r_hopf)
    c = convective_point(pH)
    Jc = jac(c, pH.vector())
    lam, vec = np.linalg.eig(Jc)
    i = int(np.argmax(lam.real))
    omega = abs(lam[i].imag)
    v = np.real(vec[:, i])
    v /= np.linalg.norm(v)

    u = np.concatenate([c, [2 * np.pi / omega, r_hopf]])
    tangent = np.concatenate([v, [0.0, 0.0]])
    f_ref = Jc @ v  # orbit velocity direction at small amplitude
    x_ref = c.copy()
    branch, h = [], h0
    while len(branch) < max_points:
        u_pred = u + h * tangent
        try:
            u_new, M, its = _correct(u_pred, base, x_ref, f_ref, tangent)
        except (RuntimeError, np.linalg.LinAlgError):
            h /= 2
            if h < 1e-7:
                break
            continue
        if u_new[3] <= 0:
            break
        sec = u_new - u
        tangent = sec / np.linalg.norm(sec)
        u = u_new
        x0, T, r = u[:3], u[3], u[4]
        orbit = _sample(x0, base.with_(r=r), T)
        branch.append(OrbitPoint(T, r, x0.copy(), np.linalg.eigvals(M), np.max(np.abs(orbit[:, 0]))))
        x_ref, f_ref = x0.copy(), rhs(x0, base.with_(r=r).vector())
        if T >= T_max:
            break
        h = min(h * (1.3 if its <= 4 else 0.7), h_max)
    return branch


def _sample(x0, p: Params, T, n_out=400):
    from .dynamics import integrate

    n = _steps(T)
    stride = max(1, n // n_out)
    return integrate(x0, p.vector(), T / n, n, stride)


def orbit_points(pt: OrbitPoint, base: Params, n_out=400):
    """Sample a computed orbit (for plotting and as a LIM basin-boundary object)."""
    return _sample(pt.x0, base.with_(r=pt.r), pt.T, n_out)


def homoclinic_estimate(branch, T_min_frac=0.6):
    """Fit r(T) = r_hom + a exp(-lam T) to the long-period end of a UPO branch."""
    from scipy.optimize import curve_fit

    T = np.array([b.T for b in branch])
    r = np.array([b.r for b in branch])
    sel = T >= T_min_frac * T.max()
    f = lambda T, rh, a, lam: rh + a * np.exp(-lam * T)
    (rh, a, lam), _ = curve_fit(f, T[sel], r[sel], p0=(r[sel][-1] - 0.1, 1.0, 1.0), maxfev=20000)
    return rh, lam
