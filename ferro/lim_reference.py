"""Brute-force reference LIM of a fixed point (CPU, FP64): ray march + bisection.

Used to grade the DynIn baseline (Phase 2) and later the GPU estimator (Phase 3).
For each unit direction d (weighted norm), march the radius outward until the
first trajectory that does not converge to the target, then bisect inside that
bracket. LIM_ref = min over directions; an upper bound that tightens with N.
"""

import numpy as np
from numba import njit, prange

from .dynamics import rk4_step


@njit(cache=True)
def classify(y0, p, xe, dt, t_max, conv_tol, escape_fn_id, escape_par):
    """(code, dmin): code 1 = converges to xe, 0 = escapes, -1 = undecided by t_max;
    dmin = closest approach to xe along the trajectory (every point of a
    non-converging trajectory lies outside the basin, so dmin is also an upper
    bound on the LIM -- the same information DynIn uses).

    escape_fn_id 0: escape when the weighted distance from xe exceeds escape_par.
    escape_fn_id 1 (legacy, WRONG for this model): escape when A < escape_par or
    distance from xe > 40. Trajectories that cross A = 0 can return to C+.
    escape_fn_id 2 (Lorenz-type C+): escape when settled within conv_tol of the
    mirror state C- = (-A, -B, C), or distance from xe > 40.
    """
    y = y0.copy()
    n = int(t_max / dt)
    dmin = np.sqrt((y[0] - xe[0]) ** 2 + (y[1] - xe[1]) ** 2 + (y[2] - xe[2]) ** 2)
    for _ in range(n):
        y = rk4_step(y, p, dt)
        d = np.sqrt((y[0] - xe[0]) ** 2 + (y[1] - xe[1]) ** 2 + (y[2] - xe[2]) ** 2)
        if d < dmin:
            dmin = d
        if d < conv_tol:
            return 1, dmin
        if escape_fn_id == 0 and d > escape_par:
            return 0, dmin
        if escape_fn_id == 1 and (y[0] < escape_par or d > 40.0):
            return 0, dmin
        if escape_fn_id == 2:
            dm2 = (y[0] + xe[0]) ** 2 + (y[1] + xe[1]) ** 2 + (y[2] - xe[2]) ** 2
            if dm2 < conv_tol * conv_tol or d > 40.0:
                return 0, dmin
    return -1, dmin


@njit(cache=True, parallel=True)
def ray_lims(dirs, p, xe, w_sqrt, r_max, dr, n_bisect, dt, t_max, conv_tol, esc_id, esc_par):
    """Per-direction escape radius, and the closest approach of any escaping
    trajectory met on that ray. Undecided trajectories count as escapes.
    Returns (escape_radius, closest_escaping_point, n_undecided); the LIM upper
    bound for the ray is min(escape_radius, closest_escaping_point).

    Note: the closest-approach bound is only valid for the unweighted norm
    (w_sqrt = 1), which is all that is used so far."""
    n = dirs.shape[0]
    out = np.full(n, np.inf)
    close = np.full(n, np.inf)
    undecided = np.zeros(n, np.int64)
    for i in prange(n):
        d = dirs[i] / w_sqrt  # unit in the weighted norm
        lo, hi = 0.0, np.inf
        r = dr
        while r <= r_max:
            c, dm = classify(xe + r * d, p, xe, dt, t_max, conv_tol, esc_id, esc_par)
            if c == -1:
                undecided[i] += 1
            if c != 1:
                if c == 0:  # closest approach only from decided escapes, never undecided
                    close[i] = min(close[i], dm)
                hi = r
                break
            lo = r
            r += dr
        if hi == np.inf:
            continue
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            c, dm = classify(xe + mid * d, p, xe, dt, t_max, conv_tol, esc_id, esc_par)
            if c == -1:
                undecided[i] += 1
            if c == 0:
                close[i] = min(close[i], dm)
            if c == 1:
                lo = mid
            else:
                hi = mid
        out[i] = hi
    return out, close, undecided


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
