"""Grid ("paper-style") reference LIM for the forced Duffing orbits, as in Szabo & Habib (2026) Sec. 3.1:
"Reference LIM values were obtained from the identification of the whole BoA from an initial condition
grid of 100 points in each direction, while 30 time sections were considered for each period."

For every orbit (F, branch) and each of the 30 phases t_j = j T/30, a 100 x 100 grid of initial conditions
in the (x, v) section around the orbit point is classified (converges to the orbit or not, same test as
the ray reference: stroboscopic distance < 1e-3 within 400 periods, RK4 200 steps per period).
LIM_grid = min over phases of the distance from the orbit point to the nearest non-converging grid point.

The paper does not give the grid window. We centre it on the orbit point with half-width W = 2.5 x the
ray reference LIM (grid spacing ~5% of the LIM), doubling W (for that section) if no non-converging point lies within W.
Starts are classified nearest-first in batches, stopping at the first batch that contains a
non-converging start (every closer start has then been shown to converge).

Writes data/phase2/duffing_grid_reference.csv (F, branch, LIM_grid, LIM_ray, W, spacing).
Run with NUMBA_NUM_THREADS=4."""
import sys, time
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, ".")
from ferro.duffing import orbit_phases, converges

ZETA, OM, NT, NG = 0.05, 1.1, 30, 100
N_PER, MAX_PER, TOL = 200, 400, 1e-3
OUT = "data/phase2/duffing_grid_reference.csv"


@njit(cache=True)
def converges_scalar(x, v, t, tx, tv, F):
    """Same test and arithmetic as ferro.duffing.converges (RK4, N_PER steps per period, stroboscopic
    distance to the orbit point of the same phase < TOL within MAX_PER periods), without array
    allocation in the inner loop."""
    dt = 2 * np.pi / OM / N_PER
    for _ in range(MAX_PER):
        for _ in range(N_PER):
            k1x = v; k1v = -2 * ZETA * v + x - x**3 + F * np.cos(OM * t)
            x2 = x + 0.5 * dt * k1x; v2 = v + 0.5 * dt * k1v; th = t + 0.5 * dt
            k2x = v2; k2v = -2 * ZETA * v2 + x2 - x2**3 + F * np.cos(OM * th)
            x3 = x + 0.5 * dt * k2x; v3 = v + 0.5 * dt * k2v
            k3x = v3; k3v = -2 * ZETA * v3 + x3 - x3**3 + F * np.cos(OM * th)
            x4 = x + dt * k3x; v4 = v + dt * k3v
            k4x = v4; k4v = -2 * ZETA * v4 + x4 - x4**3 + F * np.cos(OM * (t + dt))
            x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += dt
        if np.sqrt((x - tx)**2 + (v - tv)**2) < TOL:
            return 1
    return 0


@njit(parallel=True, cache=True)
def classify(P, t0, pts, j, F):
    out = np.empty(P.shape[0], np.int64)
    for k in prange(P.shape[0]):
        out[k] = converges_scalar(P[k, 0], P[k, 1], t0, pts[j, 0], pts[j, 1], F)
    return out


def section_lim(pts, j, F, W, batch=512):
    """Distance to the nearest non-converging start on a 100 x 100 grid of half-width W, or inf."""
    g = np.linspace(-W, W, NG)
    X, V = np.meshgrid(g, g)
    off = np.c_[X.ravel(), V.ravel()]
    d = np.hypot(off[:, 0], off[:, 1]); o = np.argsort(d); off, d = off[o], d[o]
    keep = d <= W                       # the disc of radius W is fully covered by the grid
    off, d = off[keep], d[keep]
    t0 = j * 2 * np.pi / OM / NT
    for a in range(0, len(d), batch):
        c = classify(pts[j] + off[a:a + batch], t0, pts, j, F)
        if np.any(c == 0):
            return float(d[a:a + batch][c == 0].min())
    return np.inf


def main():
    ref = pd.read_csv("data/phase2/duffing_reference.csv"); ref.columns = ["F", "branch", "ref", "x0", "v0"]
    rows = []
    t_all = time.time()
    for _, o in ref.iterrows():
        t = time.time()
        pts = orbit_phases(np.array([o.x0, o.v0]), ZETA, o.F, OM, NT, n_per_period=3000)
        lims, Ws = [], []
        for j in range(NT):
            W = 2.5 * o.ref
            while not np.isfinite(L_j := section_lim(pts, j, o.F, W)):
                W *= 2
            lims.append(L_j); Ws.append(W)
        L = min(lims); W = Ws[int(np.argmin(lims))]
        rows.append(dict(F=o.F, branch=int(o.branch), LIM_grid=L, LIM_ray=o.ref, W=W, spacing=2 * W / (NG - 1),
                         phase=int(np.argmin(lims))))
        print(f"F={o.F:.3f} {'INR' if o.branch == 0 else 'IR '}: grid {L:.4f}  ray {o.ref:.4f}  "
              f"({100 * (L / o.ref - 1):+.1f}%, spacing {2 * W / (NG - 1):.4f}, {time.time() - t:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"done in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
