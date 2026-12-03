"""Forced Duffing oscillator with negative linear stiffness (Szabo & Habib 2026, Sec. 3.1):

    x'' + 2 zeta x' - x + x^3 = F cos(omega t)

Periodic (period-1) orbits are fixed points of the stroboscopic map over one
forcing period T = 2 pi / omega. This module computes:
  * branches of period-1 orbits vs F by pseudo-arclength shooting on the map
  * a reference LIM matching DynIn's periodic-orbit definition: for each of Nt
    phases t_j = j T / Nt, the distance (in the (x, v) section at that phase) from
    the orbit point to the nearest initial condition that does not converge to
    the orbit; LIM = min over phases.
"""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def f(t, y, zeta, F, om):
    return np.array([y[1], -2 * zeta * y[1] + y[0] - y[0] ** 3 + F * np.cos(om * t)])


@njit(cache=True)
def step(t, y, dt, zeta, F, om):
    k1 = f(t, y, zeta, F, om)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1, zeta, F, om)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2, zeta, F, om)
    k4 = f(t + dt, y + dt * k3, zeta, F, om)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def flow(y0, t0, n_periods, zeta, F, om, n_per_period):
    T = 2 * np.pi / om
    dt = T / n_per_period
    y = y0.copy()
    t = t0
    for _ in range(int(n_periods * n_per_period)):
        y = step(t, y, dt, zeta, F, om)
        t += dt
    return y


@njit(cache=True)
def jac(y, zeta):
    return np.array([[0.0, 1.0], [1.0 - 3 * y[0] ** 2, -2 * zeta]])


@njit(cache=True)
def strobe_and_jac(y0, t0, zeta, F, om, n_per_period=2000):
    """One-period map from phase t0 and its Jacobian (variational equations)."""
    T = 2 * np.pi / om
    dt = T / n_per_period
    y = y0.copy()
    W = np.eye(2)
    t = t0
    for _ in range(n_per_period):
        k1y = f(t, y, zeta, F, om); k1w = jac(y, zeta) @ W
        y2 = y + 0.5 * dt * k1y
        k2y = f(t + 0.5 * dt, y2, zeta, F, om); k2w = jac(y2, zeta) @ (W + 0.5 * dt * k1w)
        y3 = y + 0.5 * dt * k2y
        k3y = f(t + 0.5 * dt, y3, zeta, F, om); k3w = jac(y3, zeta) @ (W + 0.5 * dt * k2w)
        y4 = y + dt * k3y
        k4y = f(t + dt, y4, zeta, F, om); k4w = jac(y4, zeta) @ (W + dt * k3w)
        y = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        W = W + dt / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w)
        t += dt
    return y, W


def continue_branch(y_start, F_start, zeta=0.05, om=1.1, F_max=0.6, F_min=0.0, h0=0.005, h_max=0.02,
                    direction=+1, max_points=4000):
    """Pseudo-arclength continuation of period-1 orbits (phase 0 point) in F.

    Unknowns u = (x, v, F); equations P(x, v; F) - (x, v) = 0 plus arclength.
    Returns arrays F, y (n x 2), floquet multipliers (n x 2, complex).
    """
    def solve(u_pred, tangent, u_guess):
        u = u_guess.copy()
        for _ in range(20):
            y, W = strobe_and_jac(u[:2], 0.0, zeta, u[2], om)
            h = 1e-7
            yp, _ = strobe_and_jac(u[:2], 0.0, zeta, u[2] + h, om)
            ym, _ = strobe_and_jac(u[:2], 0.0, zeta, u[2] - h, om)
            R = np.concatenate([y - u[:2], [tangent @ (u - u_pred)]])
            Jm = np.zeros((3, 3))
            Jm[:2, :2] = W - np.eye(2)
            Jm[:2, 2] = (yp - ym) / (2 * h)
            Jm[2] = tangent
            du = np.linalg.solve(Jm, -R)
            u = u + du
            if np.linalg.norm(du) < 1e-11:
                return u, W
        raise RuntimeError

    # converge the starting orbit at fixed F (Newton on the map)
    y = np.asarray(y_start, float)
    for _ in range(50):
        P, W = strobe_and_jac(y, 0.0, zeta, F_start, om)
        dy = np.linalg.solve(W - np.eye(2), -(P - y))
        y = y + dy
        if np.linalg.norm(dy) < 1e-12:
            break
    u = np.array([y[0], y[1], F_start])
    tangent = np.array([0.0, 0.0, float(direction)])
    out_F, out_y, out_mu = [], [], []
    h = h0
    while len(out_F) < max_points:
        u_pred = u + h * tangent
        try:
            u_new, W = solve(u_pred, tangent, u_pred)
        except (RuntimeError, np.linalg.LinAlgError):
            h /= 2
            if h < 1e-8:
                break
            continue
        tangent = (u_new - u) / np.linalg.norm(u_new - u)
        u = u_new
        out_F.append(u[2]); out_y.append(u[:2].copy()); out_mu.append(np.linalg.eigvals(W))
        if not (F_min <= u[2] <= F_max):
            break
        h = min(h * 1.2, h_max)
    return np.array(out_F), np.array(out_y), np.array(out_mu)


def orbit_phases(y0, zeta, F, om, Nt=30, n_per_period=3000):
    """Orbit points at the Nt phases t_j = j T / Nt (y0 is the phase-0 point)."""
    T = 2 * np.pi / om
    pts = np.empty((Nt, 2))
    y = np.asarray(y0, float).copy()
    sub = n_per_period // Nt
    dt = T / (sub * Nt)
    t = 0.0
    for j in range(Nt):
        pts[j] = y
        for _ in range(sub):
            y = step(t, y, dt, zeta, F, om)
            t += dt
    return pts


@njit(cache=True)
def converges(y0, t0, target_pts, phase_idx, zeta, F, om, n_per_period, max_periods, tol):
    """Does the trajectory from (y0, t0) converge to the orbit? Compares the
    stroboscopic points at the same phase with the orbit point at that phase.
    Returns (code, closest approach over phases sampled): code 1 = converges,
    0 = not converged within max_periods (counted as non-converging)."""
    T = 2 * np.pi / om
    dt = T / n_per_period
    y = y0.copy()
    t = t0
    tgt = target_pts[phase_idx]
    for _ in range(max_periods):
        for _ in range(n_per_period):
            y = step(t, y, dt, zeta, F, om)
            t += dt
        if np.sqrt((y[0] - tgt[0]) ** 2 + (y[1] - tgt[1]) ** 2) < tol:
            return 1
    return 0


@njit(cache=True, parallel=True)
def section_lims(orbit_pts, zeta, F, om, Nt, n_dirs, r_max, dr, n_bisect, n_per_period, max_periods, tol):
    """For each phase j and each of n_dirs directions in the (x, v) section, the
    first radius at which a trajectory started at phase j fails to converge to
    the orbit (march + bisection). Returns (Nt, n_dirs) escape radii."""
    T = 2 * np.pi / om
    out = np.full((Nt, n_dirs), np.inf)
    for idx in prange(Nt * n_dirs):
        j, k = idx // n_dirs, idx % n_dirs
        th = 2 * np.pi * (k + 0.5) / n_dirs
        d = np.array([np.cos(th), np.sin(th)])
        t0 = j * T / Nt
        c = orbit_pts[j]
        lo, hi = 0.0, np.inf
        r = dr
        while r <= r_max:
            if converges(c + r * d, t0, orbit_pts, j, zeta, F, om, n_per_period, max_periods, tol) == 1:
                lo = r
                r += dr
            else:
                hi = r
                break
        if hi == np.inf:
            continue
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            if converges(c + mid * d, t0, orbit_pts, j, zeta, F, om, n_per_period, max_periods, tol) == 1:
                lo = mid
            else:
                hi = mid
        out[j, k] = hi
    return out
