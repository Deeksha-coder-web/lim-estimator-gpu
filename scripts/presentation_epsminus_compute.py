"""Simulation data for the eps = -1, M1 = 5 presentation figures and animations.

Two parameter points, both certified (data/eps_minus/recertify_M1_5.csv):
  r/r_H = 0.985  inside the coexistence window (C+, C- stable + chaotic attractor)
  r/r_H = 0.95   below the window (only C+ and C-; long chaotic transients)

For each point:
1. LIM witness: CPU FP64 estimate_refined, 1024 directions, the same settings and seed as
   recertify_epsminus.py, so the witness is the certified one.
2. Basin slices on the plane through C+ spanned by the witness direction and C- - C+:
   a close-up (+-2.5 LIM) and a wide view containing C+ and C-.
3. Return probability: fraction of 500 starts on a sphere of radius rho around C+ that
   settle on C+, for rho/LIM from 0.5 to 4.
4. Trajectories for the animations (window point only): 300 starts on spheres at
   0.95 LIM and 1.5 LIM, sampled every 0.025, plus a long trajectory on the attractor.

Fates use the estimator's classifier: settled on C+ / on C- (within 0.05), left the
ball 10 |C+| (never happens here), or still undecided at the estimator's horizon.
Writes data/eps_minus/presentation/*.npz. Run with NUMBA_NUM_THREADS=4 (~5-10 min)."""
import math, os, sys, time
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point, eigenvalues
from ferro.scaled import scaled_arrays
from ferro.gpu_lim import estimate_refined
from ferro.lim_reference import fibonacci_sphere
from boundary_certificate import step

OUT = "data/eps_minus/presentation"
RH = 150.15668497286015
DT = 0.005
TOL = 0.05


@njit(cache=True)
def fate_t(a, b, c, v, xe, dt, nmax, tol, rfar):
    """(code, steps): 1 settled on C+, 2 on C-, 3 left r_far, 0 undecided at nmax."""
    tol2, rfar2 = tol * tol, rfar * rfar
    for i in range(nmax):
        a, b, c = step(a, b, c, v[0], v[1], v[2], v[3], dt)
        d2 = (a - xe[0])**2 + (b - xe[1])**2 + (c - xe[2])**2
        if d2 < tol2:
            return 1, i
        if (a + xe[0])**2 + (b + xe[1])**2 + (c - xe[2])**2 < tol2:
            return 2, i
        if d2 > rfar2:
            return 3, i
    return 0, nmax


@njit(parallel=True, cache=True)
def fates(X, v, xe, dt, nmax, tol, rfar):
    n = X.shape[0]
    code = np.empty(n, np.int64); steps = np.empty(n, np.int64)
    # interleaved order keeps the 4 threads balanced (slow chaotic starts are clustered)
    for k in prange(n):
        code[k], steps[k] = fate_t(X[k, 0], X[k, 1], X[k, 2], v, xe, dt, nmax, tol, rfar)
    return code, steps


@njit(parallel=True, cache=True)
def paths(X, v, dt, n_out, stride):
    """Trajectories sampled every `stride` steps: (n, n_out, 3)."""
    n = X.shape[0]
    out = np.empty((n, n_out, 3))
    for k in prange(n):
        a, b, c = X[k, 0], X[k, 1], X[k, 2]
        out[k, 0, 0], out[k, 0, 1], out[k, 0, 2] = a, b, c
        for j in range(1, n_out):
            for _ in range(stride):
                a, b, c = step(a, b, c, v[0], v[1], v[2], v[3], dt)
            out[k, j, 0], out[k, j, 1], out[k, j, 2] = a, b, c
    return out


def plane_grid(xe, e1, e2, s, t):
    S, T = np.meshgrid(s, t)
    return (xe + S[..., None] * e1 + T[..., None] * e2).reshape(-1, 3)


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = pd.read_csv("data/eps_minus/recertify_M1_5.csv")
    t_all = time.time()
    for f, name, in_window in ((0.985, "window", True), (0.95, "below", False)):
        row = rec.loc[(rec.r_over_rH - f).abs().idxmin()]
        r = float(row.r); L = float(row.LIM_certified_new)
        p = Params(r=r, M1=5.0, M3=1.1, eps=-1); xe = convective_point(p); v = p.vector()
        xm = np.array([-xe[0], -xe[1], xe[2]])
        decay = abs(np.max(eigenvalues(xe, p).real))
        T = max(250.0 if in_window else 2500.0, 4 * math.log(100) / decay)
        nmax = int(math.ceil(T / DT)); rfar = 10 * np.linalg.norm(xe)
        print(f"r/r_H = {f}: r = {r:.4f}, LIM = {L:.6f}, horizon {T:.0f}", flush=True)

        t0 = time.time()
        KW = scaled_arrays([p], "cpu", np.float64, t_min=2500.0)
        o = estimate_refined([p], fibonacci_sphere(1024), "cpu", np.float64, n_rounds=3, n_best=8, n_local=32, **KW)
        L_ref, W = float(o["LIM"][0]), o["best_witness"][0]
        print(f"  witness: refined {L_ref:.6f}, |W - C+| = {np.linalg.norm(W - xe):.6f}  ({time.time() - t0:.0f} s)", flush=True)

        e1 = (W - xe) / np.linalg.norm(W - xe)
        e2 = (xm - xe) - np.dot(xm - xe, e1) * e1; e2 /= np.linalg.norm(e2)
        cm = np.array([np.dot(xm - xe, e1), np.dot(xm - xe, e2)])  # C- in plane coordinates

        slices = {}
        n = 301
        s = np.linspace(-2.5 * L, 2.5 * L, n)
        lo = np.minimum(0, cm) ; hi = np.maximum(0, cm); mid = (lo + hi) / 2
        half = 0.85 * max(hi - lo)
        for tag, ss, tt in (("zoom", s, s), ("wide", mid[0] + np.linspace(-half, half, n), mid[1] + np.linspace(-half, half, n))):
            t0 = time.time()
            X = plane_grid(xe, e1, e2, ss, tt)
            # interleave so expensive (chaotic) pixels are spread over the threads
            perm = np.random.default_rng(1).permutation(len(X))
            c_, st_ = fates(X[perm], v, xe, DT, nmax, TOL, rfar)
            code = np.empty_like(c_); steps = np.empty_like(st_); code[perm] = c_; steps[perm] = st_
            slices[tag] = dict(s=ss, t=tt, code=code.reshape(n, n), time=(steps * DT).reshape(n, n))
            fr = [np.mean(code == k) for k in (1, 2, 0, 3)]
            print(f"  slice {tag}: C+ {fr[0]:.3f} C- {fr[1]:.3f} undecided {fr[2]:.3f} far {fr[3]:.3f}  ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        U = fibonacci_sphere(500)
        rhos = np.concatenate([np.linspace(0.5, 0.95, 4), np.linspace(1.0, 1.5, 11), np.linspace(1.6, 4.0, 13)])
        P_ret, P_cm, P_und = [], [], []
        for rho in rhos:
            c_, _ = fates(xe + rho * L * U, v, xe, DT, nmax, TOL, rfar)
            P_ret.append(np.mean(c_ == 1)); P_cm.append(np.mean(c_ == 2)); P_und.append(np.mean(c_ == 0))
        print(f"  return probability: {len(rhos)} radii x 500 starts ({time.time() - t0:.0f} s)", flush=True)

        extra = {}
        if in_window:
            t0 = time.time()
            U3 = fibonacci_sphere(300)
            for k, fac in (("in", 0.95), ("out", 1.5)):
                X0 = xe + fac * L * U3
                c_, st_ = fates(X0, v, xe, DT, nmax, TOL, rfar)
                extra[f"anim_{k}_X"] = paths(X0, v, DT, 1601, 5)          # t = 0..40, every 0.025
                extra[f"anim_{k}_dist"] = np.linalg.norm(paths(X0, v, DT, 801, 100) - xe, axis=2)  # t = 0..400, every 0.5
                extra[f"anim_{k}_code"] = c_; extra[f"anim_{k}_tsettle"] = st_ * DT; extra[f"anim_{k}_factor"] = fac
            # one long trajectory on the chaotic attractor: start from a wide-slice pixel
            # that was still undecided (wandering) at the horizon
            w = slices["wide"]; iy, ix = np.argwhere(w["code"] == 0)[0]
            x0 = xe + w["s"][ix] * e1 + w["t"][iy] * e2
            tr = paths(x0[None, :], v, 0.002, 150001, 5)[0]        # t = 0..1500, every 0.01
            extra["attractor"] = tr[10000:]                          # drop the first 100 time units
            print(f"  animation trajectories ({time.time() - t0:.0f} s)", flush=True)

        np.savez_compressed(f"{OUT}/sim_{name}.npz", f=f, r=r, LIM=L, LIM_refined=L_ref, xe=xe, xm=xm, W=W,
                            e1=e1, e2=e2, cm=cm, horizon=T, decay=decay,
                            **{f"{tag}_{k}": val for tag, d in slices.items() for k, val in d.items()},
                            rhos=rhos, P_ret=P_ret, P_cm=P_cm, P_und=P_und, **extra)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
