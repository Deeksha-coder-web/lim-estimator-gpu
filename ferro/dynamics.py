"""Fixed-step RK4 integration, Benettin Lyapunov exponents, maxima diagrams."""

import numpy as np
from numba import njit, prange

from .model import jac, rhs


@njit(cache=True)
def rk4_step(y, p, dt):
    k1 = rhs(y, p)
    k2 = rhs(y + 0.5 * dt * k1, p)
    k3 = rhs(y + 0.5 * dt * k2, p)
    k4 = rhs(y + dt * k3, p)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def integrate(y0, p, dt, n_steps, stride=1):
    """Return the trajectory sampled every `stride` steps (including y0)."""
    n_out = n_steps // stride + 1
    out = np.empty((n_out, 3))
    y = y0.copy()
    out[0] = y
    j = 1
    for i in range(1, n_steps + 1):
        y = rk4_step(y, p, dt)
        if i % stride == 0:
            out[j] = y
            j += 1
    return out


@njit(cache=True)
def _augmented(z, p):
    """State + 3x3 tangent matrix, flattened, for variational integration."""
    y = z[:3]
    W = z[3:].reshape(3, 3)
    out = np.empty(12)
    out[:3] = rhs(y, p)
    out[3:] = (jac(y, p) @ W).ravel()
    return out


@njit(cache=True)
def lyapunov_spectrum(y0, p, dt=0.01, n_transient=100_000, n_steps=400_000, renorm=10):
    """Benettin et al. (1980) with Gram-Schmidt (QR) re-orthonormalisation.

    Integrates the variational equations alongside the flow with RK4 and
    returns the three exponents in descending order.
    """
    y = y0.copy()
    for _ in range(n_transient):
        y = rk4_step(y, p, dt)
    z = np.empty(12)
    z[:3] = y
    z[3:] = np.eye(3).ravel()
    sums = np.zeros(3)
    n_renorm = 0
    for i in range(1, n_steps + 1):
        k1 = _augmented(z, p)
        k2 = _augmented(z + 0.5 * dt * k1, p)
        k3 = _augmented(z + 0.5 * dt * k2, p)
        k4 = _augmented(z + dt * k3, p)
        z = z + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % renorm == 0:
            Qm, R = np.linalg.qr(z[3:].reshape(3, 3))
            for j in range(3):
                d = R[j, j]
                if d < 0:
                    Qm[:, j] = -Qm[:, j]
                    d = -d
                sums[j] += np.log(d)
            z[3:] = Qm.ravel()
            n_renorm += 1
    return np.sort(sums / (n_renorm * renorm * dt))[::-1]


@njit(cache=True)
def largest_lyapunov(y0, p, dt=0.01, n_transient=100_000, n_steps=400_000, renorm=10):
    """Largest exponent only: one tangent vector, renormalised every `renorm` steps.

    About half the cost of the full spectrum; used for long-averaging sweeps.
    """
    y = y0.copy()
    for _ in range(n_transient):
        y = rk4_step(y, p, dt)
    v = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    total = 0.0
    for i in range(1, n_steps + 1):
        k1y = rhs(y, p)
        k1v = jac(y, p) @ v
        y2 = y + 0.5 * dt * k1y
        v2 = v + 0.5 * dt * k1v
        k2y = rhs(y2, p)
        k2v = jac(y2, p) @ v2
        y3 = y + 0.5 * dt * k2y
        v3 = v + 0.5 * dt * k2v
        k3y = rhs(y3, p)
        k3v = jac(y3, p) @ v3
        y4 = y + dt * k3y
        v4 = v + dt * k3v
        k4y = rhs(y4, p)
        k4v = jac(y4, p) @ v4
        y = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if i % renorm == 0:
            nv = np.sqrt(v @ v)
            total += np.log(nv)
            v = v / nv
    return total / (n_steps * dt)


@njit(cache=True, parallel=True)
def largest_lyapunov_sweep(y0, P, dt, n_transient, n_steps):
    out = np.empty(P.shape[0])
    for i in prange(P.shape[0]):
        out[i] = largest_lyapunov(y0, P[i], dt, n_transient, n_steps, 10)
    return out


@njit(cache=True, parallel=True)
def lyapunov_sweep(y0, P, dt, n_transient, n_steps):
    """Largest Lyapunov exponent for each row of the packed-parameter array P."""
    out = np.empty(P.shape[0])
    for i in prange(P.shape[0]):
        out[i] = lyapunov_spectrum(y0, P[i], dt, n_transient, n_steps, 10)[0]
    return out


@njit(cache=True)
def local_maxima_A(y0, p, dt, n_transient, n_steps, max_out=400):
    """Local maxima of A(t) after a transient (for maxima bifurcation diagrams)."""
    y = y0.copy()
    for _ in range(n_transient):
        y = rk4_step(y, p, dt)
    out = np.full(max_out, np.nan)
    a_prev2, a_prev = y[0], y[0]
    j = 0
    for _ in range(n_steps):
        y = rk4_step(y, p, dt)
        if a_prev > a_prev2 and a_prev >= y[0]:
            out[j] = a_prev
            j += 1
            if j == max_out:
                break
        a_prev2, a_prev = a_prev, y[0]
    if j == 0:  # converged to an equilibrium: report its A value once
        out[0] = y[0]
    return out
