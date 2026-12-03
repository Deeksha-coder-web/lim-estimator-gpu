"""Independent audit of validated LIM targets (v2 classifier), for ferro and Lorenz.

    python scripts/audit_targets.py ferro|lorenz

(1) Certificate (upper bound): replay the ray search along the point's best
    direction, collect every non-converging start and its closest approach, and take
    the start S* that sets the bound. Re-integrate S* with NO shortcuts, using RK4 at
    dt = 0.001 for t = 20 000 and SciPy DOP853 (rtol 1e-11) for t = 3 000. S* must
    not settle on C+. The certificate is its closest approach, recomputed.
(2) Ball check (no gaps below the bound): 4 000 random starts inside the ball, half of
    them on the sphere at 0.999 LIM, integrated with no shortcuts at dt = 0.002 up to
    t = 20 000. All must settle on C+ (d < 1e-6).
(3) Shortcut statistics: of 2 000 starts in the shell 1-3 LIM, how many cross A = 0
    and still settle on C+ (why the old rule was wrong).
"""
import math, sys
import numpy as np
from numba import njit, prange
from scipy.integrate import solve_ivp
sys.path.insert(0, ".")
from ferro.model import Params, convective_point, eigenvalues


@njit(cache=True)
def run(a, b, c, sig, r, bb, q, xa, xb, xc, dt, T, stop_conv):
    """Shortcut-free integration. Returns (final d to C+, min d to C+, crossed A=0?)."""
    dmin = math.sqrt((a-xa)**2+(b-xb)**2+(c-xc)**2); crossed = 0
    for _ in range(int(T / dt)):
        k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
        a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
        k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
        a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
        k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
        a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
        k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
        a += dt/6*(k1a+2*k2a+2*k3a+k4a); b += dt/6*(k1b+2*k2b+2*k3b+k4b); c += dt/6*(k1c+2*k2c+2*k3c+k4c)
        d = math.sqrt((a-xa)**2+(b-xb)**2+(c-xc)**2)
        if d < dmin: dmin = d
        if a*xa < 0: crossed = 1
        if stop_conv and d < 1e-6:
            return d, dmin, crossed
    return d, dmin, crossed


@njit(parallel=True, cache=True)
def many(X, v, xe, dt, T, stop_conv):
    out = np.empty((X.shape[0], 3))
    for i in prange(X.shape[0]):
        out[i, 0], out[i, 1], out[i, 2] = run(X[i, 0], X[i, 1], X[i, 2], v[0], v[1], v[2], v[3], xe[0], xe[1], xe[2], dt, T, stop_conv)
    return out


@njit(cache=True)
def fate(a, b, c, sig, r, bb, q, xa, xb, xc, dt, T):
    """Production classifier v2: 1 conv, 0 settled on C-, -1 undecided; plus closest approach."""
    dmin = math.sqrt((a-xa)**2+(b-xb)**2+(c-xc)**2)
    for _ in range(int(T / dt)):
        k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
        a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
        k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
        a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
        k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
        a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
        k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
        a += dt/6*(k1a+2*k2a+2*k3a+k4a); b += dt/6*(k1b+2*k2b+2*k3b+k4b); c += dt/6*(k1c+2*k2c+2*k3c+k4c)
        d = math.sqrt((a-xa)**2+(b-xb)**2+(c-xc)**2)
        if d < dmin: dmin = d
        if d < 0.05: return 1, dmin
        if (a+xa)**2+(b+xb)**2+(c-xc)**2 < 0.0025 or d > 40.0: return 0, dmin
    return -1, dmin


def replay(u, v, xe, T, dr=0.05, r_max=15.0, n_bisect=25):
    """All non-converging starts along u with their closest approaches."""
    lo, rad, starts = 0.0, dr, []
    hi = None
    while rad <= r_max:
        code, dm = fate(*(xe + rad*u), *v, *xe, 0.005, T)
        if code != 1:
            starts.append((rad, dm)); hi = rad; break
        lo = rad; rad += dr
    if hi is None:
        return []
    for _ in range(n_bisect):
        mid = 0.5*(lo+hi)
        code, dm = fate(*(xe + mid*u), *v, *xe, 0.005, T)
        if code == 1: lo = mid
        else: hi = mid; starts.append((mid, dm))
    return starts


def unit(n, rng):
    u = rng.normal(size=(n, 3)); return u / np.linalg.norm(u, axis=1)[:, None]


if __name__ == "__main__":
    name = sys.argv[1]
    N_BALL = int(sys.argv[2]) if len(sys.argv) > 2 else 4000     # half on the 0.999 LIM sphere
    N_SHELL = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    mk = (lambda r: Params(r=r)) if name == "ferro" else (lambda r: Params(r=r, Pr=10.0, M1=0.0, V=0.0, k=np.pi/np.sqrt(2)))
    val = np.genfromtxt(f"data/phase3/{name}_validated.csv", delimiter=",", names=True)
    rng = np.random.default_rng(7)
    print(f" r     | LIM      | certificate | S* d_final RK4 / DOP853 | ball: not settled / {N_BALL} | crossed A=0 yet settled / {N_SHELL}")
    n_bad = 0
    for row in val:
        p = mk(float(row["r"])); xe = convective_point(p); v = p.vector(); L = row["LIM_validated"]
        decay = abs(np.max(eigenvalues(xe, p).real)); T = max(2500.0, 4*np.log(100.0)/decay)
        u = np.array([row["best_dir_A"], row["best_dir_B"], row["best_dir_C"]])
        st = replay(u, v, xe, T)
        k = int(np.argmin([min(rad, dm) for rad, dm in st])); S = xe + st[k][0]*u
        f1, m1, _ = many(S[None, :], v, xe, 0.001, 20000.0, False)[0]
        sol = solve_ivp(lambda t, y: [v[0]*(y[1]-y[0])+v[3]*y[1]*y[2], v[1]*y[0]-y[1]-y[0]*y[2], y[0]*y[1]-v[2]*y[2]],
                        (0, 3000.0), S, method="DOP853", rtol=1e-11, atol=1e-12)
        f2 = np.linalg.norm(sol.y[:, -1] - xe)
        cert = min(st[k][0], m1)
        h = N_BALL // 2
        rad = np.r_[np.full(h, 0.999), rng.uniform(0, 1, h)**(1/3)*0.999]*L
        B = many(xe + rad[:, None]*unit(2*h, rng), v, xe, 0.002, 20000.0, True)
        notset = int(np.sum(B[:, 0] >= 1e-6))
        Sh = many(xe + (L*rng.uniform(1, 3, N_SHELL))[:, None]*unit(N_SHELL, rng), v, xe, 0.002, 20000.0, True)
        cross_settle = int(np.sum((Sh[:, 2] == 1) & (Sh[:, 0] < 1e-6)))
        ok = f1 > 1e-2 and f2 > 1e-2 and cert <= L*(1+1e-4) and notset == 0
        n_bad += not ok
        print(f"{row['r']:.2f} | {L:.5f} | {cert:.5f}     | {f1:6.2f} / {f2:6.2f}                   | {notset:4d}                     | {cross_settle:4d}   {'OK' if ok else 'CHECK'}", flush=True)
    print("all OK" if n_bad == 0 else f"{n_bad} points need attention", flush=True)
