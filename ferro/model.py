"""Generalized Lorenz model for (variable-viscosity) ferroconvection.

Canonical form (see ferro/galerkin.py for the derivation from the PDEs):

    A' = sigma (B - A) + eps * Q * B * C,      Q = sigma * m / (pi * r)
    B' = r A - B - A C
    C' = A B - b C

with
    b     = 4 pi^2 / (pi^2 + k^2)
    m     = M13 = pi k^2 M1 M3 / (pi^2 + k^2 (1 + M1) M3)        (0 <= m < pi)
    sigma = Pr * V1(V, k),  V1 = 1 - V/2 + V^2 (1/3 - 1/(2 pi^2) + 4 k^2/q^4)
    r     = Ra / Ra_s(V)    (r = 1 is the onset of stationary convection)

eps = +1 reproduces Laroze et al. (2013) eq. (16) and Jayalatha et al. (2026)
eq. (26) ("published"); eps = -1 is the sign obtained by re-deriving the
Kelvin body force from curl(mu0 M grad H) = mu0 grad M x grad H ("rederived").
The choice is unresolved and is carried explicitly everywhere.

With V = 0 this is Laroze's model with P = Pr; with M1 = 0 (m = 0) and
k = pi/sqrt(2) it is the classical Lorenz system with sigma = Pr, b = 8/3.
"""

from dataclasses import dataclass, replace

import numpy as np
from numba import njit

PUBLISHED, REDERIVED = +1, -1


def V1_factor(V, k):
    """Viscous damping factor of the flow mode, O(V^2), basic profile f = 1 - z."""
    q2 = np.pi**2 + k**2
    return 1 - V / 2 + V**2 * (1 / 3 - 1 / (2 * np.pi**2) + 4 * k**2 / q2**2)


def M13(M1, M3, k):
    return np.pi * k**2 * M1 * M3 / (np.pi**2 + k**2 * (1 + M1) * M3)


@dataclass(frozen=True)
class Params:
    """Physical parameters. Defaults: Laroze et al. (2013), Figs. 5 and 10."""

    r: float = 8.0
    Pr: float = 10.0
    M1: float = 20.0
    M3: float = 1.1
    k: float = np.pi / np.sqrt(2)
    V: float = 0.0
    eps: int = PUBLISHED

    @property
    def sigma(self):
        return self.Pr * V1_factor(self.V, self.k)

    @property
    def b(self):
        return 4 * np.pi**2 / (np.pi**2 + self.k**2)

    @property
    def m(self):
        return M13(self.M1, self.M3, self.k)

    @property
    def Q(self):
        return self.sigma * self.m / (np.pi * self.r)

    def with_(self, **kw):
        return replace(self, **kw)

    def vector(self):
        """Packed (sigma, r, b, eps*Q) for the compiled kernels."""
        return np.array([self.sigma, self.r, self.b, self.eps * self.Q])


@njit(cache=True)
def rhs(y, p):
    sigma, r, b, q = p[0], p[1], p[2], p[3]
    A, B, C = y[0], y[1], y[2]
    return np.array([sigma * (B - A) + q * B * C, r * A - B - A * C, A * B - b * C])


@njit(cache=True)
def jac(y, p):
    sigma, r, b, q = p[0], p[1], p[2], p[3]
    A, B, C = y[0], y[1], y[2]
    return np.array(
        [[-sigma, sigma + q * C, q * B], [r - C, -1.0, -A], [B, A, -b]]
    )


def fixed_points(p: Params):
    """All real equilibria: the conduction state and the convective pairs.

    Convective states satisfy B = (r - C) A, A^2 = b C / (r - C) and
    (r - C)(sigma + q C) = sigma, with q = eps Q, requiring 0 < C < r.
    """
    sigma, r, b, q = p.vector()
    pts = [np.zeros(3)]
    roots = np.roots([-q, q * r - sigma, sigma * (r - 1)]) if q != 0 else [r - 1.0]
    for C in np.atleast_1d(roots):
        if abs(np.imag(C)) > 1e-12:
            continue
        C = float(np.real(C))
        if 0 < C < r:
            A = np.sqrt(b * C / (r - C))
            B = (r - C) * A
            pts += [np.array([A, B, C]), np.array([-A, -B, C])]
    return pts


def eigenvalues(y, p: Params):
    return np.linalg.eigvals(jac(np.asarray(y, float), p.vector()))


def is_stable(y, p: Params):
    return bool(np.max(eigenvalues(y, p).real) < 0)


def convective_point(p: Params):
    """The convective equilibrium with A > 0 (None below onset)."""
    pts = [y for y in fixed_points(p) if y[0] > 0]
    return pts[0] if pts else None


def hopf_r(p: Params, r_lo=1.0 + 1e-6, r_hi=200.0, n=4000):
    """Values of r where the convective equilibrium changes stability.

    Scans max Re(eigenvalue) of the A > 0 convective state on a grid and refines
    sign changes with Brent's method. Returns a list (possibly empty).
    """
    from scipy.optimize import brentq

    def g(r):
        y = convective_point(p.with_(r=r))
        return np.nan if y is None else np.max(eigenvalues(y, p.with_(r=r)).real)

    rs = np.linspace(r_lo, r_hi, n)
    vals = np.array([g(r) for r in rs])
    out = []
    for i in range(n - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            out.append(brentq(g, rs[i], rs[i + 1], xtol=1e-12))
    return out


def lorenz_hopf(sigma, b):
    """Classical Lorenz subcritical Hopf: r_H = sigma (sigma + b + 3)/(sigma - b - 1)."""
    return sigma * (sigma + b + 3) / (sigma - b - 1)
