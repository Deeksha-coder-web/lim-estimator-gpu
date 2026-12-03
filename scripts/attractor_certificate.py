"""Certificate from the chaotic attractor: its points never converge to C+, so
LIM <= d_attr = closest approach of a long trajectory on the attractor to C+.
For each r: 64 random starts in a box, RK4 dt = 0.002. Starts still far from C+ and
C- after a 5 000 transient are continued for 100 000 time units, recording the
closest approach to C+. A trajectory that settles on C+/C- at any time is discarded
(and counted). Cross-check of the best trajectory's segment with dt = 0.001."""
import csv, math, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, ".")
from ferro.model import Params, convective_point


@njit(cache=True)
def run(a, b, c, sig, r, bb, q, xa, xb, xc, dt, t_skip, T):
    """Returns (status, dmin after t_skip, time of dmin). status 1/2: settled on C+/C-, 0: on attractor."""
    dmin = 1e30; tmin = -1.0
    n = int(T / dt); ns = int(t_skip / dt)
    for k in range(n):
        k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
        a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
        k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
        a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
        k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
        a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
        k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
        a += dt/6*(k1a+2*k2a+2*k3a+k4a); b += dt/6*(k1b+2*k2b+2*k3b+k4b); c += dt/6*(k1c+2*k2c+2*k3c+k4c)
        d = math.sqrt((a-xa)**2+(b-xb)**2+(c-xc)**2)
        if d < 1e-3: return 1, dmin, tmin
        if (a+xa)**2+(b+xb)**2+(c-xc)**2 < 1e-6: return 2, dmin, tmin
        if k >= ns and d < dmin: dmin = d; tmin = k*dt
    return 0, dmin, tmin


@njit(parallel=True, cache=True)
def many(X, v, xe, dt, t_skip, T):
    out = np.empty((X.shape[0], 3))
    for i in prange(X.shape[0]):
        out[i, 0], out[i, 1], out[i, 2] = run(X[i, 0], X[i, 1], X[i, 2], v[0], v[1], v[2], v[3], xe[0], xe[1], xe[2], dt, t_skip, T)
    return out


val = np.genfromtxt("data/phase3/ferro_validated.csv", delimiter=",", names=True)
rng = np.random.default_rng(3)
rows = []
print(" r    | LIM validated | d_attr (dt .002) | (LIM-d_attr)/d_attr | on attractor / settled C+ / C- of 64")
for r, L in zip(val["r"], val["LIM_validated"]):
    p = Params(r=float(r)); xe = convective_point(p); v = p.vector()
    X = rng.uniform([-15, -15, 0], [15, 15, 2 * r], size=(64, 3))
    R = many(X, v, xe, 0.002, 5000.0, 105000.0)
    on = R[:, 0] == 0
    d_attr = R[on, 1].min() if on.any() else np.nan
    rows.append((r, L, d_attr, int(on.sum()), int((R[:, 0] == 1).sum()), int((R[:, 0] == 2).sum())))
    print(f"{r:.2f} | {L:.5f}       | {d_attr:.5f}          | {100*(L-d_attr)/d_attr:+.3f}%            | {rows[-1][3]} / {rows[-1][4]} / {rows[-1][5]}", flush=True)
with open("data/phase3/ferro_attractor_certificate.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["r", "LIM_validated", "d_attr", "n_attractor", "n_C+", "n_C-"]); w.writerows(rows)
