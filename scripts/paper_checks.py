"""Paper A: convergence, precision and multi-crossing checks of the LIM estimator (eps = +1, M1 = 20).

1. Convergence in the numerical settings, at r = 7.8, 8.5, 8.9 (256 directions, FP64, global search):
   march step dr (0.05 -> 0.025), time step dt (0.005 -> 0.0025), convergence tolerance (0.05 -> 0.02),
   bisection depth (25 -> 40), each changed on its own against the production settings.
2. FP32 vs FP64, per direction, at all 12 certified r values (256 directions): fraction of rays whose
   escape radius agrees to 1e-4 (relative), and the LIM difference.
3. Multi-crossing audit at r = 7.8, 8.5, 8.9 (64 directions): along each ray, classify starts on the
   fine grid 0.05, 0.10, ... up to 3 x LIM, and count rays where a start returns to C+ after an earlier
   start on the same ray did not (the ray leaves the basin and re-enters it). Also: whether a march with
   step 0.1 instead of 0.05 would have stepped over the first non-returning band.

Writes data/paper/checks_convergence.csv, checks_precision.csv, checks_multicrossing.csv.
    NUMBA_NUM_THREADS=4 .venv/bin/python scripts/paper_checks.py"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point, eigenvalues
from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere
from presentation_epsminus_compute import fates

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
OUT = "data/paper"
R3 = (7.8, 8.5, 8.9)


def convergence(val):
    D = fibonacci_sphere(256)
    ps = [Params(r=r) for r in R3]
    variants = [("production (dr 0.05, dt 0.005, tol 0.05, 25 bisections)", {}),
                ("dr 0.025", dict(dr=0.025)), ("dt 0.0025", dict(dt=0.0025)),
                ("tolerance 0.02", dict(conv_tol=0.02)), ("40 bisections", dict(n_bisect=40))]
    base, rows = None, []
    for name, kw in variants:
        t = time.time()
        L = estimate(ps, D, "cpu", np.float64, **PROD, **kw)["LIM"]
        if base is None:
            base = L
        for r, l, b in zip(R3, L, base):
            rows.append(dict(variant=name, r=r, LIM=l, change_vs_production_pct=100 * (l / b - 1)))
        print(f"  {name:55s} max change {100 * np.abs(L / base - 1).max():.5f} %  ({time.time() - t:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/checks_convergence.csv", index=False)


def precision(val):
    D = fibonacci_sphere(256)
    ps = [Params(r=r) for r in val.r]
    o32 = estimate(ps, D, "cpu", np.float32, **PROD)
    o64 = estimate(ps, D, "cpu", np.float64, **PROD)
    e32, e64 = np.minimum(o32["esc"], o32["close"]).astype(float), np.minimum(o64["esc"], o64["close"])
    rel = np.abs(e32 / e64 - 1)
    rows = [dict(r=r, rays=len(D), rays_agree_1e4=int((rel[i] < 1e-4).sum()), rays_agree_1e3=int((rel[i] < 1e-3).sum()),
                 worst_ray_rel_diff=rel[i].max(), LIM_fp32=o32["LIM"][i], LIM_fp64=o64["LIM"][i],
                 LIM_diff_pct=100 * (o32["LIM"][i] / o64["LIM"][i] - 1)) for i, r in enumerate(val.r)]
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/checks_precision.csv", index=False)
    print(f"  rays agreeing to 1e-4: {d.rays_agree_1e4.sum()} of {d.rays.sum()} "
          f"({100 * d.rays_agree_1e4.sum() / d.rays.sum():.2f} %); to 1e-3: {100 * d.rays_agree_1e3.sum() / d.rays.sum():.2f} %; "
          f"max LIM difference {d.LIM_diff_pct.abs().max():.5f} %", flush=True)


def multicrossing(val):
    rows = []
    for r in R3:
        p = Params(r=r); xe = convective_point(p); v = p.vector()
        L = float(val.loc[(val.r - r).abs().idxmin(), "LIM_validated"])
        decay = abs(np.max(eigenvalues(xe, p).real)); T = max(250.0, 4 * math.log(100) / decay)
        U = fibonacci_sphere(64); radii = np.arange(1, int(3 * L / 0.05) + 1) * 0.05
        X = (xe[None, None, :] + radii[None, :, None] * U[:, None, :]).reshape(-1, 3)
        t = time.time()
        code, _ = fates(X, v, xe, 0.005, int(math.ceil(T / 0.005)), 0.05, 40.0)
        ret = (code.reshape(len(U), len(radii)) == 1)
        n_reenter, n_skip = 0, 0
        for j in range(len(U)):
            bad = np.flatnonzero(~ret[j])
            if len(bad) == 0:
                continue
            first = bad[0]
            if ret[j, first + 1:].any():
                n_reenter += 1
            coarse = np.flatnonzero(~ret[j, 1::2])           # march with step 0.1: radii 0.1, 0.2, ...
            if len(coarse) and radii[1::2][coarse[0]] > radii[first] + 0.05 + 1e-9:
                n_skip += 1                                    # the 0.1 march steps over the first non-returning band
        rows.append(dict(r=r, rays=len(U), radii_per_ray=len(radii), max_radius=radii[-1], LIM=L,
                         rays_reentering=n_reenter, rays_missed_by_step_0p1=n_skip))
        print(f"  r = {r}: {n_reenter} of {len(U)} rays leave and re-enter the basin within 3 x LIM; "
              f"step 0.1 would skip the first band on {n_skip} rays ({time.time() - t:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/checks_multicrossing.csv", index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    val = pd.read_csv("data/phase3/ferro_validated.csv")
    print("1. convergence"); convergence(val)
    print("2. FP32 vs FP64 per ray"); precision(val)
    print("3. multi-crossing audit"); multicrossing(val)


if __name__ == "__main__":
    main()
