"""Independent SymPy re-derivation of the Lorenz-type ferroconvection model.

Starts from the 2D Boussinesq ferrohydrodynamic perturbation equations in the
form used by Laroze, Siddheshwar & Pleiner (CNSNS 18:2436, 2013), eqs. (6)-(8),
optionally with the variable-viscosity terms of Jayalatha et al. (EPJ Plus
141:289, 2026), eq. (13), and projects them onto the minimal Lorenz modes

    psi   = a1 sin(pi z) sin(k x)
    theta = a2 sin(pi z) cos(k x) + a3 sin(2 pi z)
    phi   = a4 cos(pi z) cos(k x) + a5 cos(2 pi z)

with stress-free, isothermal, d(phi)/dz = 0 boundaries at z = 0, 1.

Sign conventions (reconstructed; the PDF text extraction drops minus signs):
velocity v = (-psi_z, 0, psi_x); material derivative
D/Dt f = f_t + psi_x f_z - psi_z f_x; body force per unit volume
Ra * [P1 e_z + M1 (grad theta) phi_z] with P1 = (1 + M1) theta - M1 phi_z.
These conventions reproduce Finlayson's stationary Rayleigh number, which is
checked in the tests.
"""

import sympy as sp

x, z, t = sp.symbols("x z t", real=True)
k, P, Ra, M1, M3, V = sp.symbols("k P Ra M1 M3 V", positive=True)
pi = sp.pi


def _proj(expr, mode):
    """Galerkin projection <expr, mode> over one roll wavelength and the layer."""
    integrand = sp.expand(expr * mode)
    return sp.integrate(sp.integrate(integrand, (x, 0, 2 * pi / k)), (z, 0, 1))


def derive(viscosity="constant", f_profile=None, order=2, nl_magnetic_sign=1):
    """Return the amplitude ODEs {a1', a2', a3'} and the slaved magnetic modes.

    viscosity: "constant" (Laroze 2013) or "variable" (EPJ Plus 2026, eq. 13),
    where mu(z)/mu0 = g1(z) = 1/(1 + V f(z)), expanded to O(V**order).
    f_profile: basic-state profile f(z); defaults to 1 - z (hot bottom plate).
    nl_magnetic_sign: +1 uses the curl of Laroze's own force Sigma (their eq. 2);
    -1 flips the nonlinear magnetic term to match the sign printed in their eq. (6).
    """
    a = sp.symbols("a1:6", real=True)
    a1, a2, a3, a4, a5 = a
    psi = a1 * sp.sin(pi * z) * sp.sin(k * x)
    th = a2 * sp.sin(pi * z) * sp.cos(k * x) + a3 * sp.sin(2 * pi * z)
    ph = a4 * sp.cos(pi * z) * sp.cos(k * x) + a5 * sp.cos(2 * pi * z)

    # Magnetic potential equation (8) is quasi-static: solve for a4, a5.
    mag = sp.diff(ph, z, 2) + M3 * sp.diff(ph, x, 2) - sp.diff(th, z)
    m4 = sp.cos(pi * z) * sp.cos(k * x)
    m5 = sp.cos(2 * pi * z)
    slaved = sp.solve([_proj(mag, m4), _proj(mag, m5)], [a4, a5], dict=True)[0]

    lap = lambda f: sp.diff(f, x, 2) + sp.diff(f, z, 2)
    adv = lambda f: sp.diff(psi, x) * sp.diff(f, z) - sp.diff(psi, z) * sp.diff(f, x)

    # Vorticity equation, curl of the momentum balance (y component).
    force_curl = (
        -(1 + M1) * sp.diff(th, x)
        + M1 * sp.diff(ph, x, z)
        + nl_magnetic_sign * M1 * (sp.diff(th, x) * sp.diff(ph, z, 2) - sp.diff(th, z) * sp.diff(ph, x, z))
    )
    if viscosity == "constant":
        visc = lap(lap(psi))
    elif viscosity == "variable":
        f = (1 - z) if f_profile is None else f_profile
        g1 = sum((-V * f) ** n for n in range(order + 1))
        dg, d2g = sp.diff(g1, z), sp.diff(g1, z, 2)
        visc = (
            g1 * lap(lap(psi))
            + 2 * dg * sp.diff(lap(psi), z)
            - d2g * (sp.diff(psi, x, 2) - sp.diff(psi, z, 2))
        )
    else:
        raise ValueError(viscosity)
    # (1/P) D/Dt lap(psi) = visc - Ra * curl(F); the advection of lap(psi) vanishes
    # for a single Fourier mode because lap(psi) is proportional to psi.
    mom_rhs = visc - Ra * force_curl
    lap_psi_dot = lap(psi).diff(a1)  # coefficient of a1' in lap(psi)_t

    m1 = sp.sin(pi * z) * sp.sin(k * x)
    m2 = sp.sin(pi * z) * sp.cos(k * x)
    m3 = sp.sin(2 * pi * z)
    norm = lambda m: _proj(m, m)

    a1dot = P * _proj(mom_rhs, m1) / _proj(lap_psi_dot, m1)
    th_rhs = sp.diff(psi, x) + lap(th) - adv(th)
    a2dot = _proj(th_rhs, m2) / norm(m2)
    a3dot = _proj(th_rhs, m3) / norm(m3)

    odes = [sp.simplify(e.subs(slaved)) for e in (a1dot, a2dot, a3dot)]
    return dict(zip(("a1", "a2", "a3"), odes)), slaved, a


def stationary_rayleigh(odes, a):
    """Ra at which the conduction state has a zero eigenvalue (stationary onset)."""
    lin = sp.Matrix([sp.diff(odes[n], v) for n in ("a1", "a2") for v in a[:2]]).reshape(2, 2)
    lin = lin.subs({v: 0 for v in a})
    return sp.simplify(sp.solve(sp.Eq(lin.det(), 0), Ra)[0])


if __name__ == "__main__":
    odes, slaved, a = derive("constant")
    print("slaved magnetic modes:", slaved)
    for n, e in odes.items():
        print(f"{n}' =", sp.collect(sp.expand(e), a))
    print("Ra_s =", sp.factor(stationary_rayleigh(odes, a)))
