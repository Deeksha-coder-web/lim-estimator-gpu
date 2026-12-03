"""Paper A: certified reference LIMs for three more benchmark cases (eps = +1, M3 = 1.1, Pr = 10,
k = pi/sqrt(2)), the same r grids the DynIn round-2 runs use (matlab/run_dynin_benchmark_cases.m):

  M1_0_lorenz  M1 = 0 (classical Lorenz)   r = 24.10 ... 24.60
  M1_5         M1 = 5,  r/r_H = 0.92 ... 0.99
  M1_50        M1 = 50, r/r_H = 0.90 ... 0.98

Every point gets the evidence chain of the M1 = 20 references (phase3_validated_v2.py,
boundary_certificate.py, audit_targets.py, attractor_certificate.py, paper_audit_runs.py horizon):

  ref      FP64, 1024 Fibonacci directions + 3 refinement rounds (8 best x 32, 0.3 rad halved), the
           reference settings (dt 0.005, dr 0.05, r_max 15, 25 bisections, t_min 2500, decay-scaled
           horizon, closest-approach cap, undecided = non-returning). The one change: r_far = 10 |C+|
           instead of 40, because the M1 = 0 chaotic attractor reaches ~47 from C+; a larger r_far can
           only make fewer starts count as escaped. Also the best direction re-run at a 4x horizon.
  horizon  certified best direction + 16 directions in a 0.1-rad cone, t_min = 250 / 2500 / 1e4 / 4e4
  cert     boundary-pair certificate along the best direction (RK4 dt 5e-4 and 1e-3, d < 1e-6 within
           t = 20 000, 45 halvings, pair followed while |L - H| < 1e-4): a rigorous upper bound
  ball     1000 starts inside the reference ball, half on the 0.999 LIM sphere, shortcut-free RK4
           dt 0.002 up to t = 20 000; all must settle on C+ (d < 1e-6)
  attr     closest approach of the chaotic attractor to C+ (32 box starts, 5 000 transient, 50 000 recorded)
  est      the production estimator with its benchmark settings unchanged (FP32, t_min 250, r_far 40):
           N = 64 and 256 global, and 256 + refinement; timed per value (run with NUMBA_NUM_THREADS=1 for timings)

    .venv/bin/python scripts/paper_new_cases.py <part> <case> [i0 i1]     (i0:i1 = subset of the 6 points)
Writes data/paper/cases/<part>_<case>.csv (rows for other points are kept)."""
import math, os, sys, time
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point, eigenvalues, hopf_r
from ferro.gpu_lim import estimate, estimate_refined, _cone
from ferro.lim_reference import fibonacci_sphere
from boundary_certificate import converges, pair_bound
from audit_targets import many as ball_many, unit

OUT = "data/paper/cases"
CASES = {
    "M1_0_lorenz": (0.0, [24.10, 24.20, 24.30, 24.40, 24.50, 24.60]),
    "M1_5": (5.0, [10.213676, 10.435712, 10.657749, 10.768767, 10.879785, 10.990803]),
    "M1_50": (50.0, [7.663401, 7.833699, 8.003997, 8.174294, 8.259443, 8.344592]),
}
REF = dict(esc_mode=1, close_undecided=True)              # all other settings: estimate() defaults = reference settings
PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)  # the benchmark production settings, unchanged


def mk(M1, r):
    return Params(r=r, M1=M1)


def r_far(p):
    return 10.0 * float(np.linalg.norm(convective_point(p)))


def save(rows, part, case):
    path = f"{OUT}/{part}_{case}.csv"
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.r.round(6).isin(new.r.round(6))], new]).sort_values("r")
    new.to_csv(path, index=False)


def ref_row(case, r):
    d = pd.read_csv(f"{OUT}/ref_{case}.csv")
    row = d.loc[(d.r - r).abs().idxmin()]
    assert abs(row.r - r) < 1e-9, f"no reference for r = {r}"
    u = np.array([row.best_dir_A, row.best_dir_B, row.best_dir_C])
    return row, u / np.linalg.norm(u)


def ref(case, rs, M1):
    ps = [mk(M1, r) for r in rs]
    rf = np.array([r_far(p) for p in ps])
    t = time.time()
    o = estimate_refined(ps, fibonacci_sphere(1024), "cpu", np.float64, n_rounds=3, n_best=8, n_local=32, r_far=rf, **REF)
    el = time.time() - t
    B = o["best_dir"][:, None, :]
    o1 = estimate(ps, B, "cpu", np.float64, r_far=rf, **REF)
    o4 = estimate(ps, B, "cpu", np.float64, r_far=rf, t_min=10000.0, horizon_factor=16 * np.log(100.0), **REF)
    rH = float(np.atleast_1d(hopf_r(ps[0]))[0])
    rows = []
    for i, (p, r) in enumerate(zip(ps, rs)):
        xe = convective_point(p); lam = eigenvalues(xe, p)
        rows.append(dict(r=r, M1=M1, r_over_rH=r / rH, LIM_ref=o["LIM"][i], LIM_global_1024=o["LIM_global"][i],
                         LIM_round1=o["LIM_rounds"][1, i], LIM_round2=o["LIM_rounds"][2, i],
                         best_dir_LIM_T1=o1["LIM"][i], best_dir_LIM_T4=o4["LIM"][i],
                         undecided_total=int(o["undecided_total"][i]), t_max=o["t_max"][i], decay=abs(lam.real.max()),
                         Cplus_A=xe[0], Cplus_B=xe[1], Cplus_C=xe[2], r_far=rf[i], seconds_per_value=el / len(ps),
                         best_dir_A=o["best_dir"][i, 0], best_dir_B=o["best_dir"][i, 1], best_dir_C=o["best_dir"][i, 2]))
        print(f"{case} r = {r}: LIM {o['LIM'][i]:.6f} (global {o['LIM_global'][i]:.6f}, rounds "
              + " / ".join(f"{x:.6f}" for x in o["LIM_rounds"][:, i]) + f"); best dir T1 {o1['LIM'][i]:.6f} T4 {o4['LIM'][i]:.6f}"
              + f"; undecided {int(o['undecided_total'][i])}; t_max {o['t_max'][i]:.0f}", flush=True)
    print(f"{case}: refined run {el:.0f} s for {len(ps)} values", flush=True)
    save(rows, "ref", case)


def horizon(case, rs, M1):
    rng = np.random.default_rng(3); rows = []
    for r in rs:
        row, u = ref_row(case, r); p = mk(M1, r)
        D = np.vstack([u, _cone(u, 16, 0.1, rng)])
        Ls = []
        for tm in (250.0, 2500.0, 10000.0, 40000.0):
            t = time.time(); L = float(estimate([p], D, "cpu", np.float64, r_far=r_far(p), t_min=tm, **REF)["LIM"][0]); Ls.append(L)
            rows.append(dict(r=r, t_min=tm, LIM_17dirs=L, LIM_ref=row.LIM_ref, seconds=time.time() - t))
        print(f"{case} r = {r}: LIM along worst directions at t_min 250 / 2500 / 1e4 / 4e4: " + " / ".join(f"{x:.6f}" for x in Ls)
              + f" | max change {100 * (max(Ls) / min(Ls) - 1):.2e} % | ref {row.LIM_ref:.6f}", flush=True)
    save(rows, "horizon", case)


def cert(case, rs, M1):
    rows = []
    for r in rs:
        row, u = ref_row(case, r); p = mk(M1, r); xe = convective_point(p); v = p.vector()
        esc = float(estimate([p], u[None, :], "cpu", np.float64, r_far=r_far(p), **REF)["esc"][0, 0])
        res = dict(r=r, LIM_ref=row.LIM_ref, esc_best_dir=esc)
        for dt in (5e-4, 1e-3):
            lo, hi = 0.98 * esc, 1.02 * esc
            ok = converges(xe + lo * u, v, xe, dt, 20000.0) and not converges(xe + hi * u, v, xe, dt, 20000.0)
            if not ok:
                res[f"cert_dt{dt:g}"] = np.nan; res[f"t_closest_dt{dt:g}"] = np.nan
                print(f"{case} r = {r}: bracket failed at dt {dt:g} (esc {esc:.6f})", flush=True); continue
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if converges(xe + mid * u, v, xe, dt, 20000.0): lo = mid
                else: hi = mid
            c, tb = pair_bound(xe + lo * u, xe + hi * u, v, xe, dt, 20000.0, 1e-4)
            res[f"cert_dt{dt:g}"] = c; res[f"t_closest_dt{dt:g}"] = tb
        c = res["cert_dt0.0005"]
        res["ref_minus_cert_pct"] = 100 * (row.LIM_ref - c) / c
        rows.append(res)
        print(f"{case} r = {r}: ref {row.LIM_ref:.6f} | certificate dt 5e-4 {c:.6f}, dt 1e-3 {res['cert_dt0.001']:.6f} "
              f"| (ref - cert)/cert {res['ref_minus_cert_pct']:+.2e} % | closest pass at t = {res['t_closest_dt0.0005']:.1f}", flush=True)
    save(rows, "cert", case)


def ball(case, rs, M1, n=1000):
    rng = np.random.default_rng(7); rows = []
    for r in rs:
        row, _ = ref_row(case, r); p = mk(M1, r); xe = convective_point(p); v = p.vector(); L = row.LIM_ref
        h = n // 2
        rad = np.r_[np.full(h, 0.999), rng.uniform(0, 1, h) ** (1 / 3) * 0.999] * L
        t = time.time()
        B = ball_many(xe + rad[:, None] * unit(2 * h, rng), v, xe, 0.002, 20000.0, True)
        notset = int(np.sum(B[:, 0] >= 1e-6))
        rows.append(dict(r=r, LIM_ref=L, n_starts=2 * h, n_not_settled=notset, max_final_d=B[:, 0].max(), seconds=time.time() - t))
        print(f"{case} r = {r}: ball 0.999 x {L:.6f}: {notset} of {2 * h} starts not settled on C+ "
              f"(max final distance {B[:, 0].max():.1e}) [{time.time() - t:.0f} s]", flush=True)
    save(rows, "ball", case)


@njit(cache=True)
def _attr_run(a, b, c, sig, r, bb, q, xa, xb, xc, dt, t_skip, T):
    """As attractor_certificate.run: status 1/2 settled on C+/C-, 0 still on the attractor; closest approach after t_skip."""
    dmin = 1e30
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
        if d < 1e-3: return 1.0, dmin
        if (a+xa)**2+(b+xb)**2+(c-xc)**2 < 1e-6: return 2.0, dmin
        if k >= ns and d < dmin: dmin = d
    return 0.0, dmin


@njit(parallel=True, cache=True)
def _attr_many(X, v, xe, dt, t_skip, T):
    out = np.empty((X.shape[0], 2))
    for i in prange(X.shape[0]):
        out[i, 0], out[i, 1] = _attr_run(X[i, 0], X[i, 1], X[i, 2], v[0], v[1], v[2], v[3], xe[0], xe[1], xe[2], dt, t_skip, T)
    return out


def attr(case, rs, M1):
    rng = np.random.default_rng(3); rows = []
    for r in rs:
        row, _ = ref_row(case, r); p = mk(M1, r); xe = convective_point(p); v = p.vector()
        w = 20.0 if M1 == 0 else 15.0
        X = rng.uniform([-w, -w, 0], [w, w, 2 * r], size=(32, 3))
        t = time.time(); R = _attr_many(X, v, xe, 0.002, 5000.0, 55000.0)
        on = R[:, 0] == 0
        d = R[on, 1].min() if on.any() else np.nan
        rows.append(dict(r=r, LIM_ref=row.LIM_ref, d_attr=d, n_attractor=int(on.sum()), n_Cplus=int((R[:, 0] == 1).sum()),
                         n_Cminus=int((R[:, 0] == 2).sum())))
        print(f"{case} r = {r}: attractor closest approach {d:.5f} vs LIM {row.LIM_ref:.5f} "
              f"({rows[-1]['n_attractor']} / {rows[-1]['n_Cplus']} / {rows[-1]['n_Cminus']} of 32 on attractor / C+ / C-) [{time.time() - t:.0f} s]", flush=True)
    save(rows, "attr", case)


def est(case, rs, M1):
    ps = [mk(M1, r) for r in rs]
    estimate(ps[:1], fibonacci_sphere(4), "cpu", np.float32, **dict(PROD, t_min=10.0, horizon_factor=0.0))   # compile
    estimate_refined(ps[:1], fibonacci_sphere(4), "cpu", np.float32, n_rounds=1, n_best=1, n_local=2, **dict(PROD, t_min=10.0, horizon_factor=0.0))
    tgt = np.array([ref_row(case, r)[0].LIM_ref for r in rs])
    res = {}
    for name, f in (("N64_global", lambda: estimate(ps, fibonacci_sphere(64), "cpu", np.float32, **PROD)),
                    ("N256_global", lambda: estimate(ps, fibonacci_sphere(256), "cpu", np.float32, **PROD)),
                    ("N256_refined", lambda: estimate_refined(ps, fibonacci_sphere(256), "cpu", np.float32, **PROD))):
        t = time.time(); o = f(); res[name] = (o["LIM"], (time.time() - t) / len(ps))
    rows = []
    for i, r in enumerate(rs):
        d = dict(r=r, LIM_ref=tgt[i], threads=os.environ.get("NUMBA_NUM_THREADS", "default"))
        for name, (L, s) in res.items():
            d[f"LIM_{name}"] = L[i]; d[f"err_pct_{name}"] = 100 * (L[i] / tgt[i] - 1); d[f"s_per_value_{name}"] = s
        rows.append(d)
        print(f"{case} r = {r}: ref {tgt[i]:.6f} | " + " | ".join(f"{n} {d['LIM_' + n]:.6f} ({d['err_pct_' + n]:+.4f} %)" for n in res), flush=True)
    print(f"{case}: s per value " + ", ".join(f"{n} {s:.2f}" for n, (_, s) in res.items()), flush=True)
    save(rows, "est", case)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    part, case = sys.argv[1], sys.argv[2]
    M1, rs = CASES[case]
    if len(sys.argv) > 4:
        rs = rs[int(sys.argv[3]):int(sys.argv[4])]
    for r in rs:   # the model must match the MATLAB asserts / the Params defaults
        p = mk(M1, r); assert p.eps == 1 and p.M3 == 1.1 and p.Pr == 10.0 and abs(p.k - np.pi / np.sqrt(2)) < 1e-15
    {"ref": ref, "horizon": horizon, "cert": cert, "ball": ball, "attr": attr, "est": est}[part](case, rs, M1)
