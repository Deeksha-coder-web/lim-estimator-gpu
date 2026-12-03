"""Paper A audit: runs that strengthen claims resting on one run, one setting or an inference.
eps = +1, M1 = 20, M3 = 1.1, Pr = 10 (the benchmark case). Each part is one subcommand, < 15 min on 4 threads.

  timing   matched-accuracy timings repeated 3x (N = 8, 16, 32, 64; global, FP32; run with NUMBA_NUM_THREADS=1)
  bs       basin stability: 3 boxes x seed 7, plus a second seed for the main box; 6 values of r
  norm     weighted norms checked with directions uniform in the WEIGHTED metric + 3 weighted refinement rounds
  hopf     our own near-Hopf LIMs at r/r_H = 0.995 and 0.997 (256 dirs + refinement, FP32; horizon scaled)
  linger   is the basin boundary the stable manifold of the periodic orbit? The boundary along the certified
           worst direction is bisected (as in boundary_certificate.py); both sides of the pair are followed:
           minimum distance to the orbit and time spent near it, against a control start at 0.9 x boundary
  horizon  horizon independence along the worst directions: t_min = 250, 2 500, 10 000, 40 000
           (certified best direction + 16 directions in a 0.1-rad cone)
Writes data/paper/audit_<part>.csv.   .venv/bin/python scripts/paper_audit_runs.py <part>"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point, eigenvalues, hopf_r
from ferro.gpu_lim import estimate, estimate_refined, _cone
from ferro.lim_reference import fibonacci_sphere
from presentation_epsminus_compute import fates, paths

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
OUT = "data/paper"
VAL = pd.read_csv("data/phase3/ferro_validated.csv")
R6 = (7.8, 8.2, 8.5, 8.7, 8.8, 8.9)


def timing():
    ps = [Params(r=r) for r in VAL.r]; tgt = VAL.LIM_validated.values
    estimate(ps[:1], fibonacci_sphere(4), "cpu", np.float32, **dict(PROD, t_min=10.0, horizon_factor=0.0))
    rows = []
    for n in (8, 16, 32, 64):
        for rep in range(3):
            t = time.time(); o = estimate(ps, fibonacci_sphere(n), "cpu", np.float32, **PROD); el = time.time() - t
            err = 100 * (o["LIM"] / tgt - 1)
            rows.append(dict(n_dirs=n, repeat=rep + 1, s_per_value=el / len(ps), mean_abs_err=np.abs(err).mean(), max_abs_err=np.abs(err).max()))
        d = pd.DataFrame(rows); s = d[d.n_dirs == n].s_per_value
        print(f"N = {n:3d}: {s.median():.2f} s per value (runs {', '.join(f'{x:.2f}' for x in s)})", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/audit_timing.csv", index=False)


def bs():
    boxes = {"tight": ([-12, -12, 0], [12, 12, 20]), "main": ([-15, -15, -5], [15, 15, 25]), "wide": ([-25, -25, -10], [25, 25, 40])}
    rows = []
    for r in R6:
        p = Params(r=r); xe = convective_point(p); v = p.vector()
        T = max(250.0, 4 * math.log(100) / abs(np.max(eigenvalues(xe, p).real)))
        for (name, (lo, hi)), seed in list(zip(boxes.items(), (7, 7, 7))) + [(("main", boxes["main"]), 11)]:
            lo, hi = np.array(lo, float), np.array(hi, float)
            X = lo + (hi - lo) * np.random.default_rng(seed).random((8000, 3))
            code, _ = fates(X, v, xe, 0.005, int(math.ceil(T / 0.005)), 0.05, 1e6)
            f = [np.mean(code == k) for k in (1, 2, 0)]
            rows.append(dict(r=r, box=name, seed=seed, BS_Cplus=f[0], BS_Cminus=f[1], BS_chaotic=f[2], se=math.sqrt(f[0] * (1 - f[0]) / 8000)))
            print(f"r = {r}: box {name:5s} seed {seed:2d}: BS C+ {f[0]:.4f}  C- {f[1]:.4f}  chaotic {f[2]:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/audit_bs.csv", index=False)


def _weighted_lim(p, Dg, n=1024, rounds=3, n_best=8, n_local=32):
    """LIM in the norm ||Dg * x||: directions uniform in the weighted metric, refinement in the weighted metric."""
    xe = convective_point(p); rng = np.random.default_rng(0)
    W = fibonacci_sphere(n)                                   # unit vectors in weighted coordinates
    def run(Wd):
        U = Wd / Dg; U /= np.linalg.norm(U, axis=1, keepdims=True)   # physical directions
        o = estimate([p], U, "cpu", np.float32, **PROD)
        dx = o["witness"][0] - xe
        ok = np.minimum(o["esc"][0], o["close"][0]) < 1e29
        d = np.where(ok, np.linalg.norm(dx * Dg, axis=1), np.inf)
        return d
    Wall, dall = W, run(W); angle = 0.3
    for _ in range(rounds):
        best = np.argsort(dall)[:n_best]
        new = np.concatenate([_cone(Wall[b], n_local, angle, rng) for b in best])
        Wall = np.concatenate([Wall, new]); dall = np.concatenate([dall, run(new)]); angle *= 0.5
    return dall.min(), dall[:n].min()


def norm():
    old = pd.read_csv(f"{OUT}/norm_sensitivity.csv")
    rows = []
    for r in (7.8, 8.5, 8.9):
        p = Params(r=r); xe = convective_point(p); o = old[(old.r - r).abs() < 1e-9].iloc[0]
        for name, Dg in (("equil", 1 / np.abs(xe)), ("attract", 1 / np.array([o.s_A, o.s_B, o.s_C]))):
            t = time.time(); L_ref, L_glob = _weighted_lim(p, Dg)
            rows.append(dict(r=r, norm=name, LIM_weighted_uniform_refined=L_ref, LIM_weighted_uniform_global=L_glob,
                             LIM_from_euclidean_dirs=o[f"LIM_{name}"]))
            print(f"r = {r}: {name:7s} weighted-uniform + refined {L_ref:.4f} (global {L_glob:.4f}) | from Euclidean dirs {o[f'LIM_{name}']:.4f} ({time.time() - t:.0f} s)", flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/audit_norm.csv", index=False)
    for name in ("equil", "attract"):
        s = d[d.norm == name].set_index("r").LIM_weighted_uniform_refined
        print(f"{name}: ratio LIM(8.9)/LIM(7.8) = {s[8.9] / s[7.8]:.4f}")


def hopf():
    rH = hopf_r(Params())[0]; rows = []
    for f in (0.995, 0.997):
        p = Params(r=f * rH); t = time.time()
        o = estimate_refined([p], fibonacci_sphere(256), "cpu", np.float32, n_rounds=3, n_best=8, n_local=32, esc_mode=1, close_undecided=True, t_min=1000.0)
        L = float(o["LIM"][0])
        rows.append(dict(r_over_rH=f, r=p.r, LIM=L, t_max=float(o["t_max"][0]), sqrt_law_383=3.83 * math.sqrt(rH - p.r)))
        print(f"r/r_H = {f}: LIM {L:.5f} | 3.83*sqrt(r_H - r) = {3.83 * math.sqrt(rH - p.r):.5f} | t_max {o['t_max'][0]:.0f} ({time.time() - t:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/audit_hopf.csv", index=False)


def _correct_at_r(x0, T, p, tol=1e-11, maxit=30):
    """Newton on (x0, T) with a phase condition; copied from scripts/upo_certificate.py (that module writes
    data/phase3/ferro_upo_certificate.csv when imported, so it is not imported here)."""
    from ferro.model import rhs
    from ferro.continuation import flow_monodromy
    v = p.vector(); x_ref = x0.copy(); f_ref = rhs(x_ref, v)
    for _ in range(maxit):
        n = max(2000, int(T / 1e-3))
        y, M = flow_monodromy(x0, v, T, n)
        F = np.r_[y - x0, (x0 - x_ref) @ f_ref]
        if np.linalg.norm(F) < tol:
            return x0, T
        J = np.zeros((4, 4)); J[:3, :3] = M - np.eye(3); J[:3, 3] = rhs(y, v); J[3, :3] = f_ref
        d = np.linalg.solve(J, -F); x0 = x0 + d[:3]; T = T + d[3]
    raise RuntimeError("Newton did not converge")


def linger():
    from ferro.continuation import continue_upo
    rows = []
    branch = continue_upo(Params(r=8.4), T_max=60.0); rb = np.array([b.r for b in branch])
    for r in (7.8, 8.5, 8.9):
        row = VAL.loc[(VAL.r - r).abs().idxmin()]
        p = Params(r=r); xe = convective_point(p); v = p.vector()
        u = np.array([row.best_dir_A, row.best_dir_B, row.best_dir_C]); u /= np.linalg.norm(u); L = float(row.LIM_validated)
        k = int(np.argmin(np.abs(rb - r))); x0, T = _correct_at_r(branch[k].x0.copy(), branch[k].T, p)
        orb = paths(x0[None, :], v, T / 4000, 4001, 1)[0]
        # the basin boundary along u, bisected as in scripts/boundary_certificate.py (dt 1e-3, t <= 20 000)
        from boundary_certificate import converges
        esc = float(estimate([p], u[None, :], "cpu", np.float64, esc_mode=1, close_undecided=True)["esc"][0, 0])
        lo, hi = 0.98 * esc, 1.02 * esc
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if converges(xe + mid * u, v, xe, 1e-3, 20000.0): lo = mid
            else: hi = mid
        for label, rad in (("boundary, returning side", lo), ("boundary, escaping side", hi), ("control 0.9 x boundary", 0.9 * lo)):
            tr = paths((xe + rad * u)[None, :], v, 0.001, 600001, 10)[0]       # t = 0 ... 600, every 0.01
            dist = np.array([np.min(np.linalg.norm(orb - x, axis=1)) for x in tr[::5]])  # every 0.05
            near = dist < 0.05
            rows.append(dict(r=r, start=label, radius=rad, LIM=L, min_dist_to_orbit=dist.min(), time_within_0p05=near.sum() * 0.05,
                             end_dist_to_Cplus=float(np.linalg.norm(tr[-1] - xe)), min_dist_to_Cplus=float(np.linalg.norm(tr - xe, axis=1).min())))
            print(f"r = {r} {label:15s}: min distance to orbit {dist.min():.2e}, time within 0.05 of it {near.sum() * 0.05:6.1f}, "
                  f"distance to C+ at t = 600 {np.linalg.norm(tr[-1] - xe):.3f} | boundary along u {rad:.6f} vs LIM {L:.6f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/audit_linger.csv", index=False)


def horizon():
    rng = np.random.default_rng(3); rows = []
    for r in R6:
        row = VAL.loc[(VAL.r - r).abs().idxmin()]; p = Params(r=r)
        u = np.array([row.best_dir_A, row.best_dir_B, row.best_dir_C]); u /= np.linalg.norm(u)
        D = np.vstack([u, _cone(u, 16, 0.1, rng)])
        Ls = []
        for tm in (250.0, 2500.0, 10000.0, 40000.0):
            t = time.time(); L = float(estimate([p], D, "cpu", np.float64, esc_mode=1, close_undecided=True, t_min=tm)["LIM"][0]); Ls.append(L)
            rows.append(dict(r=r, t_min=tm, LIM_17dirs=L, seconds=time.time() - t))
        print(f"r = {r}: LIM along worst directions at t_min 250 / 2500 / 1e4 / 4e4: " + " / ".join(f"{x:.6f}" for x in Ls)
              + f" | max change {100 * (max(Ls) / min(Ls) - 1):.2e} %", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/audit_horizon.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"timing": timing, "bs": bs, "norm": norm, "hopf": hopf, "linger": linger, "horizon": horizon}[sys.argv[1]]()
