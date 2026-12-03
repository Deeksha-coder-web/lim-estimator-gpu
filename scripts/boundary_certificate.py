"""Rigorous certificate for the LIM upper bound via the basin boundary.

If start L converges to C+ and start H does not (accurate integrator), the segment
[L, H] contains a basin-boundary point b. The boundary is invariant, so phi_t(b)
is a boundary point for every t, and LIM <= |phi_t(b) - C+| <= max(|phi_t(L) - C+|,
|phi_t(H) - C+|) + |phi_t(L) - phi_t(H)| (the image segment is short while
the pair stays together).

For each r, along the validated best direction:
- Bisect [L, H] down to 1e-12 with a shortcut-free fine integrator (RK4, dt = 5e-4;
  converged = d < 1e-6 to C+ within t = 20 000).
- Integrate the pair and take the minimum over t of the bound above.
- Repeat with dt = 1e-3 as a consistency check.
"""
import csv, math, sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from ferro.model import Params, convective_point
from ferro.gpu_lim import estimate


@njit(cache=True)
def step(a, b, c, sig, r, bb, q, dt):
    k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
    a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
    k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
    a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
    k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
    a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
    k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
    return (a+dt/6*(k1a+2*k2a+2*k3a+k4a), b+dt/6*(k1b+2*k2b+2*k3b+k4b), c+dt/6*(k1c+2*k2c+2*k3c+k4c))


@njit(cache=True)
def converges(x, v, xe, dt, T):
    a, b, c = x
    for _ in range(int(T / dt)):
        a, b, c = step(a, b, c, v[0], v[1], v[2], v[3], dt)
        if (a-xe[0])**2+(b-xe[1])**2+(c-xe[2])**2 < 1e-12:
            return True
    return False


@njit(cache=True)
def pair_bound(L, H, v, xe, dt, T, sep_max):
    a1, b1, c1 = L; a2, b2, c2 = H
    best = 1e30; tbest = 0.0
    for k in range(int(T / dt)):
        a1, b1, c1 = step(a1, b1, c1, v[0], v[1], v[2], v[3], dt)
        a2, b2, c2 = step(a2, b2, c2, v[0], v[1], v[2], v[3], dt)
        sep = math.sqrt((a1-a2)**2+(b1-b2)**2+(c1-c2)**2)
        if sep > sep_max:
            break
        d1 = math.sqrt((a1-xe[0])**2+(b1-xe[1])**2+(c1-xe[2])**2)
        d2 = math.sqrt((a2-xe[0])**2+(b2-xe[1])**2+(c2-xe[2])**2)
        bnd = max(d1, d2) + sep
        if bnd < best:
            best = bnd; tbest = (k+1)*dt
    return best, tbest


if __name__ == "__main__":
    val = np.genfromtxt("data/phase3/ferro_validated.csv", delimiter=",", names=True)
    rows = []
    print(" r    | LIM validated | certificate dt 5e-4 | dt 1e-3  | (LIM-cert)/cert | t of closest pass")
    for row in val:
        r = float(row["r"]); p = Params(r=r); xe = convective_point(p); v = p.vector()
        u = np.array([row["best_dir_A"], row["best_dir_B"], row["best_dir_C"]])
        esc = estimate([p], u[None, :], "cpu", np.float64, esc_mode=1, close_undecided=True)["esc"][0, 0]
        certs = []
        for dt in (5e-4, 1e-3):
            lo, hi = 0.98 * esc, 1.02 * esc
            assert converges(xe + lo*u, v, xe, dt, 20000.0) and not converges(xe + hi*u, v, xe, dt, 20000.0), "bracket"
            for _ in range(45):
                mid = 0.5*(lo+hi)
                if converges(xe + mid*u, v, xe, dt, 20000.0): lo = mid
                else: hi = mid
            cert, tb = pair_bound(xe + lo*u, xe + hi*u, v, xe, dt, 20000.0, 1e-4)
            certs.append((cert, tb))
        L = row["LIM_validated"]
        rows.append((r, L, certs[0][0], certs[1][0], certs[0][1]))
        print(f"{r:.2f} | {L:.5f}       | {certs[0][0]:.5f}             | {certs[1][0]:.5f}  | {100*(L-certs[0][0])/certs[0][0]:+.4f}%        | {certs[0][1]:.1f}", flush=True)
    with open("data/phase3/ferro_boundary_certificate.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["r", "LIM_validated", "cert_dt5e-4", "cert_dt1e-3", "t_closest"]); w.writerows(rows)
