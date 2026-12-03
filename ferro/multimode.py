"""Higher-mode Galerkin truncations of the ferroconvection PDEs (truncation check).

Same PDEs and boundary conditions as ferro/galerkin.py (Laroze et al. 2013,
eqs. 6-8, stress-free), in the x-reflection-symmetric subspace that contains the
Lorenz modes:

    psi   = sum a_pq sin(q pi z) sin(p k x),   p = 1..P, q = 1..N
    theta = sum b_pq sin(q pi z) cos(p k x),   p = 0..P, q = 1..N
    phi   slaved:  c_pq = -q pi b_pq / (q^2 pi^2 + M3 p^2 k^2),  mode cos(q pi z) cos(p k x)

Vorticity and heat equations, time in units of d^2/kappa:

    (1/P)[lap(psi)_t + J(psi, lap psi)] = lap^2 psi + Ra[(1+M1) theta_x - M1 phi_xz]
                                          + eps Ra M1 (theta_x phi_zz - theta_z phi_xz)
    theta_t + J(psi, theta) = psi_x + lap(theta),      J(f, g) = f_x g_z - f_z g_x

eps = +1 is Laroze's printed eq. (6); eps = -1 is the curl of their eq. (2).
Projections are computed by exact-in-x / Gauss-Legendre-in-z quadrature, giving
dy/dt = L y + N(y, y) with constant tensors.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@dataclass
class Truncation:
    P: int
    N: int
    k: float = np.pi / np.sqrt(2)
    modes: list = None  # optional explicit subset [("psi"|"theta", p, q), ...]

    def mode_list(self):
        if self.modes is not None:
            return list(self.modes)
        out = [("psi", p, q) for p in range(1, self.P + 1) for q in range(1, self.N + 1)]
        out += [("theta", p, q) for p in range(0, self.P + 1) for q in range(1, self.N + 1)]
        return out


def _fields(trunc: Truncation, M3, nx, nz):
    """Basis fields and the derivatives the equations need, on the quadrature grid."""
    k = trunc.k
    x = np.arange(nx) * (2 * np.pi / k) / nx
    zg, wz = np.polynomial.legendre.leggauss(nz)
    z, wz = 0.5 * (zg + 1), 0.5 * wz
    X, Z = np.meshgrid(x, z, indexing="ij")
    W = np.outer(np.full(nx, (2 * np.pi / k) / nx), wz)
    F = {}
    for kind, p, q in trunc.mode_list():
        sx, cx = np.sin(p * k * X), np.cos(p * k * X)
        sz, cz = np.sin(q * np.pi * Z), np.cos(q * np.pi * Z)
        kp, kq = p * k, q * np.pi
        if kind == "psi":
            F[(kind, p, q)] = dict(
                base=sz * sx, x=kp * sz * cx, z=kq * cz * sx,
                lap=-(kp**2 + kq**2) * sz * sx,
                lap_x=-(kp**2 + kq**2) * kp * sz * cx,
                lap_z=-(kp**2 + kq**2) * kq * cz * sx,
                kappa=kp**2 + kq**2,
            )
        else:
            c = -kq / (kq**2 + M3 * kp**2)  # slaved magnetic potential coefficient
            F[(kind, p, q)] = dict(
                base=sz * cx, x=-kp * sz * sx, z=kq * cz * cx,
                phi_xz=c * kp * kq * sz * sx, phi_zz=-c * kq**2 * cz * cx,
                kappa=kp**2 + kq**2,
            )
    return F, W


def build_parts(trunc: Truncation, M1, M3, nx=None, nz=None):
    """Parameter-independent pieces: the model is
    L = Pr*Lvisc + Lheat + Ra*Pr*Lbuoy,   Nt = Nadv + Nvort + eps*Ra*M1*Pr*Nmag.

    Projections are vectorised: each product field is projected onto all modes
    at once with the weighted basis matrix.
    """
    modes = trunc.mode_list()
    n = len(modes)
    pmax = max(p for _, p, _ in modes)
    qmax = max(q for _, _, q in modes)
    nx = nx or 4 * pmax + 4
    nz = nz or max(48, 8 * qmax)
    F, W = _fields(trunc, M3, nx, nz)
    Bw = np.array([(F[m]["base"] * W).ravel() for m in modes])
    norms = np.array([np.sum(F[m]["base"] ** 2 * W) for m in modes])
    proj_all = lambda field: Bw @ field.ravel() / norms
    is_psi = np.array([m[0] == "psi" for m in modes])
    kap = np.array([F[m]["kappa"] for m in modes])
    Lvisc, Lheat, Lbuoy = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    Nadv, Nvort, Nmag = np.zeros((n, n, n)), np.zeros((n, n, n)), np.zeros((n, n, n))
    Lvisc[is_psi, is_psi] = -kap[is_psi]
    Lheat[~is_psi, ~is_psi] = -kap[~is_psi]
    for j, mj in enumerate(modes):
        if mj[0] == "theta":
            pr = proj_all((1 + M1) * F[mj]["x"] - M1 * F[mj]["phi_xz"])
            Lbuoy[is_psi, j] = -pr[is_psi] / kap[is_psi]
        else:
            pr = proj_all(F[mj]["x"])
            Lheat[~is_psi, j] += pr[~is_psi]
    for j, mj in enumerate(modes):
        for l, ml in enumerate(modes):
            if mj[0] == "psi" and ml[0] == "psi":
                pr = proj_all(F[mj]["x"] * F[ml]["lap_z"] - F[mj]["z"] * F[ml]["lap_x"])
                Nvort[is_psi, j, l] = pr[is_psi] / kap[is_psi]
            elif mj[0] == "theta" and ml[0] == "theta":
                pr = proj_all(F[mj]["x"] * F[ml]["phi_zz"] - F[mj]["z"] * F[ml]["phi_xz"])
                Nmag[is_psi, j, l] = -pr[is_psi] / kap[is_psi]
            elif mj[0] == "psi" and ml[0] == "theta":
                pr = proj_all(F[mj]["x"] * F[ml]["z"] - F[mj]["z"] * F[ml]["x"])
                Nadv[~is_psi, j, l] = -pr[~is_psi]
    for A in (Lvisc, Lheat, Lbuoy, Nadv, Nvort, Nmag):
        A[np.abs(A) < 1e-12] = 0.0
    return dict(Lvisc=Lvisc, Lheat=Lheat, Lbuoy=Lbuoy, Nadv=Nadv, Nvort=Nvort, Nmag=Nmag)


def assemble(parts, Pr, Ra, M1, eps):
    # The vorticity advection enters as (1/kap) J and is NOT multiplied by Pr:
    # (1/P)(-kap a' + J) = ...  =>  a' = ... + J/kap.
    L = Pr * parts["Lvisc"] + parts["Lheat"] + Ra * Pr * parts["Lbuoy"]
    Nt = parts["Nadv"] + parts["Nvort"] + eps * Ra * M1 * Pr * parts["Nmag"]
    return L, Nt


def build(trunc: Truncation, Pr, Ra, M1, M3, eps, nx=None, nz=None):
    """Return (L, Nt) with dy/dt = L y + sum_jl Nt[i, j, l] y_j y_l."""
    return assemble(build_parts(trunc, M1, M3, nx, nz), Pr, Ra, M1, eps)


@njit(cache=True)
def mm_rhs(y, L, Nt):
    n = y.shape[0]
    out = L @ y
    for i in range(n):
        s = 0.0
        for j in range(n):
            if y[j] == 0.0:
                continue
            for l in range(n):
                s += Nt[i, j, l] * y[j] * y[l]
        out[i] += s
    return out


@njit(cache=True)
def mm_jac(y, L, Nt):
    n = y.shape[0]
    J = L.copy()
    for i in range(n):
        for j in range(n):
            for l in range(n):
                c = Nt[i, j, l]
                if c != 0.0:
                    J[i, j] += c * y[l]
                    J[i, l] += c * y[j]
    return J


@njit(cache=True)
def mm_rk4(y, L, Nt, dt):
    k1 = mm_rhs(y, L, Nt)
    k2 = mm_rhs(y + 0.5 * dt * k1, L, Nt)
    k3 = mm_rhs(y + 0.5 * dt * k2, L, Nt)
    k4 = mm_rhs(y + dt * k3, L, Nt)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def mm_largest_lyapunov(y0, L, Nt, dt, n_transient, n_steps, renorm=10):
    y = y0.copy()
    for _ in range(n_transient):
        y = mm_rk4(y, L, Nt, dt)
    v = np.ones(y.shape[0]) / np.sqrt(y.shape[0])
    total = 0.0
    for i in range(1, n_steps + 1):
        # RK4 on the variational equation, Jacobian frozen per stage
        k1y = mm_rhs(y, L, Nt)
        k1v = mm_jac(y, L, Nt) @ v
        y2 = y + 0.5 * dt * k1y
        k2y = mm_rhs(y2, L, Nt)
        k2v = mm_jac(y2, L, Nt) @ (v + 0.5 * dt * k1v)
        y3 = y + 0.5 * dt * k2y
        k3y = mm_rhs(y3, L, Nt)
        k3v = mm_jac(y3, L, Nt) @ (v + 0.5 * dt * k2v)
        y4 = y + dt * k3y
        k4y = mm_rhs(y4, L, Nt)
        k4v = mm_jac(y4, L, Nt) @ (v + dt * k3v)
        y = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if i % renorm == 0:
            nv = np.sqrt(v @ v)
            total += np.log(nv)
            v = v / nv
    return total / (n_steps * dt)


@njit(cache=True, parallel=True)
def mm_lle_sweep(y0, Ls, Nts, dt, n_transient, n_steps):
    out = np.empty(Ls.shape[0])
    for i in prange(Ls.shape[0]):
        out[i] = mm_largest_lyapunov(y0, Ls[i], Nts[i], dt, n_transient, n_steps, 10)
    return out


def ras(k, M1, M3):
    q2 = k**2 + np.pi**2
    return q2**3 * (k**2 * M3 + np.pi**2) / (k**2 * (k**2 * (1 + M1) * M3 + np.pi**2))


def convective_branch(trunc, Pr, M1, M3, eps, r_values):
    """Newton-continued convective equilibrium and its max Re(eigenvalue) along r."""
    from scipy.optimize import fsolve

    modes = trunc.mode_list()
    i_psi, i_th, i_02 = modes.index(("psi", 1, 1)), modes.index(("theta", 1, 1)), modes.index(("theta", 0, 2))
    Rs = ras(trunc.k, M1, M3)
    parts = build_parts(trunc, M1, M3)
    out, y = [], None
    for r in r_values:
        L, Nt = assemble(parts, Pr, r * Rs, M1, eps)
        if y is None:  # lift the 3-mode Lorenz equilibrium (a1 = alpha A, ...)
            q2 = trunc.k**2 + np.pi**2
            C = r - 1.0
            A = np.sqrt(4 * np.pi**2 / q2 * C / (r - C))
            y = np.zeros(len(modes))
            y[i_psi] = np.sqrt(2) * q2 / (np.pi * trunc.k) * A
            y[i_th] = np.sqrt(2) / (np.pi * r) * A
            y[i_02] = -C / (np.pi * r)
        y, info, ier, _ = fsolve(lambda v: mm_rhs(v, L, Nt), y, fprime=lambda v: mm_jac(v, L, Nt),
                                 full_output=True, xtol=1e-12)
        ok = ier == 1 and abs(y[i_psi]) > 1e-8
        lam = np.max(np.linalg.eigvals(mm_jac(y, L, Nt)).real) if ok else np.nan
        out.append((r, lam, y.copy()))
    return out


# --- Sparse representation (nonzero triads only) for large truncations --------


def to_sparse(Nt):
    idx = np.argwhere(Nt != 0.0)
    return idx[:, 0].copy(), idx[:, 1].copy(), idx[:, 2].copy(), Nt[idx[:, 0], idx[:, 1], idx[:, 2]].copy()


@njit(cache=True)
def sp_rhs(y, L, I, J, K, C):
    out = L @ y
    for n in range(C.shape[0]):
        out[I[n]] += C[n] * y[J[n]] * y[K[n]]
    return out


@njit(cache=True)
def sp_jac(y, L, I, J, K, C):
    out = L.copy()
    for n in range(C.shape[0]):
        out[I[n], J[n]] += C[n] * y[K[n]]
        out[I[n], K[n]] += C[n] * y[J[n]]
    return out


def convective_branch_sparse(trunc, Pr, M1, M3, eps, r_values):
    """Same as convective_branch, with sparse triads (for >100 modes)."""
    from scipy.optimize import fsolve

    modes = trunc.mode_list()
    i_psi, i_th, i_02 = modes.index(("psi", 1, 1)), modes.index(("theta", 1, 1)), modes.index(("theta", 0, 2))
    Rs = ras(trunc.k, M1, M3)
    parts = build_parts(trunc, M1, M3)
    out, y = [], None
    for r in r_values:
        L, Nt = assemble(parts, Pr, r * Rs, M1, eps)
        S = to_sparse(Nt)
        if y is None:
            q2 = trunc.k**2 + np.pi**2
            C = r - 1.0
            A = np.sqrt(4 * np.pi**2 / q2 * C / (r - C))
            y = np.zeros(len(modes))
            y[i_psi] = np.sqrt(2) * q2 / (np.pi * trunc.k) * A
            y[i_th] = np.sqrt(2) / (np.pi * r) * A
            y[i_02] = -C / (np.pi * r)
        y, info, ier, _ = fsolve(lambda v: sp_rhs(v, L, *S), y, fprime=lambda v: sp_jac(v, L, *S),
                                 full_output=True, xtol=1e-12)
        ok = ier == 1 and abs(y[i_psi]) > 1e-8
        lam = np.max(np.linalg.eigvals(sp_jac(y, L, *S)).real) if ok else np.nan
        out.append((r, lam, y.copy()))
    return out
