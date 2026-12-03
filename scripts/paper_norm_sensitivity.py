"""Paper A: sensitivity of the LIM to the phase-space norm (gate G2; eps = +1, M1 = 20, r = 7.8 ... 8.9).

All production LIMs use the plain Euclidean norm in (A, B, C). Here the same estimator run
(FP32, 1024 directions, global search) supplies, for every direction that found a boundary, the
boundary point (the witness). The LIM in a weighted norm ||D x|| is then the smallest weighted distance from C+
to any witness:
  euclid  : D = I (production)
  equil   : D = diag(1/|A*|, 1/|B*|, 1/C*), each variable scaled by its value at C+
  attract : D = diag(1/s_A, 1/s_B, 1/s_C), scaled by the standard deviation of each variable on the
            chaotic attractor (time series of 500 time units after a 300-unit transient)
The witness set is found with Euclidean-uniform directions, so a weighted LIM is an upper bound that is
exact only if the weighted worst direction is sampled; the weighted values are reported with that caveat.

Reported: LIM in each norm, normalised by its value at r = 7.8, to compare the shape of the curves, and
the angle between the Euclidean and the weighted worst directions.
Writes data/paper/norm_sensitivity.csv.
    NUMBA_NUM_THREADS=4 .venv/bin/python scripts/paper_norm_sensitivity.py"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point
from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere
from presentation_epsminus_compute import paths

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
OUT = "data/paper"


def attractor_std(p):
    """Standard deviation of A, B, C on the chaotic attractor, from a start just outside 2 x LIM."""
    xe = convective_point(p); v = p.vector()
    for k in range(60):
        u = np.random.default_rng(k).normal(size=3); u /= np.linalg.norm(u)
        tr = paths((xe + 6.0 * u)[None, :], v, 0.005, 160001, 5)[0]     # t = 0 ... 4000, every 0.025
        late = tr[12000:]                                                # after t = 300
        if min(np.linalg.norm(late - xe, axis=1).min(), np.linalg.norm(late - xe * [-1, -1, 1], axis=1).min()) > 0.5:
            return late[:20000].std(axis=0)
    raise RuntimeError("no chaotic trajectory found")


def main():
    os.makedirs(OUT, exist_ok=True)
    val = pd.read_csv("data/phase3/ferro_validated.csv")
    ps = [Params(r=r) for r in val.r]
    t = time.time()
    o = estimate(ps, fibonacci_sphere(1024), "cpu", np.float32, **PROD)
    print(f"estimator run: {time.time() - t:.0f} s; LIM vs certified max diff "
          f"{100 * np.abs(o['LIM'] / val.LIM_validated.values - 1).max():.4f} %", flush=True)
    rows = []
    for i, p in enumerate(ps):
        xe = convective_point(p)
        found = np.minimum(o["esc"][i], o["close"][i]) < 1e29   # rays that found a boundary (others return C+ itself)
        dx = o["witness"][i][found] - xe
        s = attractor_std(p)
        out = dict(r=p.r, rays_with_boundary=int(found.sum()))
        best = {}
        for name, Dg in (("euclid", np.ones(3)), ("equil", 1 / np.abs(xe)), ("attract", 1 / s)):
            d = np.linalg.norm(dx * Dg, axis=1); j = int(np.argmin(d))
            out[f"LIM_{name}"] = d[j]; best[name] = dx[j] / np.linalg.norm(dx[j])
        for name in ("equil", "attract"):
            out[f"angle_deg_{name}"] = float(np.degrees(np.arccos(np.clip(best["euclid"] @ best[name], -1, 1))))
        out.update(s_A=s[0], s_B=s[1], s_C=s[2], A=xe[0], B=xe[1], C=xe[2])
        rows.append(out)
        print(f"r = {p.r:.1f}: euclid {out['LIM_euclid']:.4f} | equil {out['LIM_equil']:.4f} "
              f"(worst direction moves {out['angle_deg_equil']:.0f} deg) | attract {out['LIM_attract']:.4f} "
              f"({out['angle_deg_attract']:.0f} deg)", flush=True)
    d = pd.DataFrame(rows)
    for name in ("euclid", "equil", "attract"):
        d[f"{name}_rel"] = d[f"LIM_{name}"] / d[f"LIM_{name}"].iloc[0]
    d.to_csv(f"{OUT}/norm_sensitivity.csv", index=False)
    np.savez_compressed(f"{OUT}/norm_sensitivity_witnesses.npz", r=val.r.values, witness=o["witness"], esc=o["esc"], close=o["close"])
    print(d[["r", "euclid_rel", "equil_rel", "attract_rel"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
