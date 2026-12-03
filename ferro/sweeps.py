"""Parallel parameter sweeps for Phase 1 (bifurcation diagrams, LLE maps, coexistence)."""

import numpy as np
from numba import njit, prange

from .dynamics import largest_lyapunov, local_maxima_A, rk4_step
from .model import Params


def pack(params_list):
    return np.array([p.vector() for p in params_list])


@njit(cache=True, parallel=True)
def maxima_sweep(y0, P, dt, n_transient, n_steps, max_out):
    out = np.empty((P.shape[0], max_out))
    for i in prange(P.shape[0]):
        out[i] = local_maxima_A(y0, P[i], dt, n_transient, n_steps, max_out)
    return out


@njit(cache=True, parallel=True)
def settle_sweep(Y0, P, dt, n_steps):
    """Final states from each initial condition (rows of Y0) for each parameter row.

    Returns an array of shape (n_params, n_ics, 3). Trajectories that leave a
    large ball are marked with NaN (never happens for this dissipative flow,
    but kept as a guard).
    """
    n_p, n_ic = P.shape[0], Y0.shape[0]
    out = np.empty((n_p, n_ic, 3))
    for idx in prange(n_p * n_ic):
        i, j = idx // n_ic, idx % n_ic
        y = Y0[j].copy()
        for _ in range(n_steps):
            y = rk4_step(y, P[i], dt)
            if abs(y[0]) + abs(y[1]) + abs(y[2]) > 1e6:
                y[:] = np.nan
                break
        out[i, j] = y
    return out


def classify_coexistence(param_grid, ics, dt=0.01, n_steps=200_000, tol=1e-3):
    """For each Params, report (fp_stable, frac_ics_not_on_fp).

    fp_stable: the convective equilibria C+- are linearly stable.
    frac_not_on_fp: fraction of initial conditions whose trajectory, after
    n_steps, is not within tol of C+ or C- (i.e. lands on another attractor or
    is still transient). Coexistence = fp_stable and frac_not_on_fp > 0.
    """
    from .model import convective_point, is_stable

    P = pack(param_grid)
    finals = settle_sweep(np.asarray(ics, float), P, dt, n_steps)
    stable = np.zeros(len(param_grid), bool)
    frac = np.zeros(len(param_grid))
    for i, p in enumerate(param_grid):
        c = convective_point(p)
        if c is None:
            frac[i] = 1.0
            continue
        stable[i] = is_stable(c, p)
        cm = c * np.array([-1, -1, 1])
        d = np.minimum(
            np.linalg.norm(finals[i] - c, axis=1), np.linalg.norm(finals[i] - cm, axis=1)
        )
        frac[i] = np.mean(~(d < tol))
    return stable, frac


@njit(cache=True, parallel=True)
def _long_settle(Y0, P, CP, dt, n_steps, tol, n_lle):
    """Integrate each (param, ic) for n_steps; if not within tol of C+-, measure a
    finite-time largest Lyapunov exponent over n_lle further steps."""
    n_p, n_ic = P.shape[0], Y0.shape[0]
    settled = np.zeros((n_p, n_ic), np.bool_)
    lle = np.full((n_p, n_ic), np.nan)
    for idx in prange(n_p * n_ic):
        i, j = idx // n_ic, idx % n_ic
        y = Y0[j].copy()
        c = CP[i]
        for _ in range(n_steps):
            y = rk4_step(y, P[i], dt)
        dp = np.sqrt((y[0] - c[0]) ** 2 + (y[1] - c[1]) ** 2 + (y[2] - c[2]) ** 2)
        dm = np.sqrt((y[0] + c[0]) ** 2 + (y[1] + c[1]) ** 2 + (y[2] - c[2]) ** 2)
        if min(dp, dm) < tol:
            settled[i, j] = True
        else:
            lle[i, j] = largest_lyapunov(y, P[i], dt, 0, n_lle, 10)
    return settled, lle


def refine_coexistence(param_grid, ics, dt=0.01, n_steps=2_000_000, tol=1e-3, n_lle=200_000):
    """Re-test candidate coexistence points with a 10x longer horizon.

    Returns (n_off, lle_max) per parameter point: the number of initial
    conditions still off C+- after t = n_steps*dt, and the largest finite-time
    Lyapunov exponent among them (> 0: chaotic attractor or a transient longer
    than the horizon; ~ 0: a coexisting periodic orbit).
    """
    from .model import convective_point

    P = pack(param_grid)
    CP = np.array([convective_point(p) for p in param_grid])
    settled, lle = _long_settle(np.asarray(ics, float), P, CP, dt, n_steps, tol, n_lle)
    n_off = (~settled).sum(axis=1)
    lle_max = np.where(n_off > 0, np.nanmax(np.where(settled, -np.inf, lle), axis=1), np.nan)
    return n_off, lle_max


def lorenz_params(**kw):
    return Params(Pr=10.0, M1=0.0, V=0.0, k=np.pi / np.sqrt(2), **kw)
