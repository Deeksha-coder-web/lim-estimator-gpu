"""Paper A: convergence study in the long-transient zone (Stage 4 review, recommended step 2).
eps = +1, M3 = 1.1, Pr = 10. Six points just below the lower edge of the chaos-coexistence window,
where the LIM at finite horizon depended on the horizon and FP32 values were not reproducible:

  M1 = 1 (0.925 r_H), 2 (0.905, disputed), 4 (0.884, disputed), 6 (0.880, disputed), 8 (0.872), 10 (0.872)

Below the edge there is no chaotic attractor, only chaotic transients; every start eventually settles on C+ or
C-. The LIM is then well defined (distance to the boundary of the C+ basin) and the finite-horizon value must
converge as the horizon grows, once it exceeds the transient lifetime by a wide margin.

  life  <i>         lifetimes: 1000 uniform starts in the box A, B in [-15, 15], C in [0, 2r]; RK4 dt 0.005 up to
                    t = 40 000; time to settle on C+ or C- (within 0.05). Survival fraction and exponential tail fit.
  lim   <i> <tmin>  FP64, 1024 directions + 3 refinement rounds, the reference settings with t_min = <tmin>.
  hz    <i>         the best direction of the largest-t_min `lim` run + 16 directions in a 0.1-rad cone, at
                    t_min = 2 500, 10 000, 20 000, 40 000, 80 000 (the 4x checks).
  cert  <i>         boundary-pair certificate along the best direction of the largest-t_min `lim` run, as in
                    boundary_certificate.py but with t = 100 000 (transients here last up to ~1e4): dt 5e-4 and 1e-3.
  ball  <i>         1000 starts inside the ball (half on the 0.999 LIM sphere), RK4 dt 0.002 up to t = 100 000.
Writes data/paper/transient/<part>.csv (rows for other points / settings kept)."""
import math, os, sys, time
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, ".")
from ferro.model import Params, convective_point, eigenvalues, hopf_r
from ferro.gpu_lim import estimate, estimate_refined, _cone
from ferro.lim_reference import fibonacci_sphere

OUT = "data/paper/transient"
POINTS = [(1.0, 0.925), (2.0, 0.905), (4.0, 0.884), (6.0, 0.880), (8.0, 0.872), (10.0, 0.872)]
KW = dict(esc_mode=1, close_undecided=True)


def point(i):
    M1, frac = POINTS[i]
    rH = float(np.atleast_1d(hopf_r(Params(r=8.0, M1=M1)))[0])
    return Params(r=frac * rH, M1=M1), M1, frac, rH


def save(rows, part, keys):
    path = f"{OUT}/{part}.csv"; new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        k_old = old[keys].round(6).astype(str).agg("|".join, axis=1); k_new = new[keys].round(6).astype(str).agg("|".join, axis=1)
        new = pd.concat([old[~k_old.isin(k_new)], new]).sort_values(keys)
    new.to_csv(path, index=False)


@njit(cache=True)
def _settle(a, b, c, sig, r, bb, q, xa, xb, xc, dt, T):
    """(outcome 1 = C+, 2 = C-, 0 = still wandering, settle time)."""
    n = int(T / dt)
    for k in range(n):
        k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
        a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
        k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
        a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
        k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
        a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
        k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
        a += dt/6*(k1a+2*k2a+2*k3a+k4a); b += dt/6*(k1b+2*k2b+2*k3b+k4b); c += dt/6*(k1c+2*k2c+2*k3c+k4c)
        if (a-xa)**2+(b-xb)**2+(c-xc)**2 < 0.0025: return 1, (k+1)*dt
        if (a+xa)**2+(b+xb)**2+(c-xc)**2 < 0.0025: return 2, (k+1)*dt
    return 0, T


@njit(parallel=True, cache=True)
def _settle_many(X, v, xe, dt, T):
    out = np.empty((X.shape[0], 2))
    for i in prange(X.shape[0]):
        out[i, 0], out[i, 1] = _settle(X[i, 0], X[i, 1], X[i, 2], v[0], v[1], v[2], v[3], xe[0], xe[1], xe[2], dt, T)
    return out


def life(i):
    p, M1, frac, rH = point(i); xe = convective_point(p); v = p.vector()
    X = np.random.default_rng(5).uniform([-15, -15, 0], [15, 15, 2 * p.r], size=(1000, 3))
    t = time.time(); R = _settle_many(X, v, xe, 0.005, 40000.0)
    tt = R[:, 1]; out = R[:, 0]
    surv = {f"surv_t{int(s)}": float(np.mean(tt > s)) for s in (250, 1000, 2500, 5000, 10000, 20000, 40000 - 1)}
    tail = tt[(tt > 250) & (out > 0)]
    tau = float(np.mean(tail - 250)) if len(tail) > 10 else np.nan     # exponential tail: mean excess = tau
    row = dict(M1=M1, r_over_rH=frac, r=p.r, n=len(X), frac_Cplus=float(np.mean(out == 1)), frac_Cminus=float(np.mean(out == 2)),
               frac_wandering_t40000=float(np.mean(out == 0)), tau_tail=tau, median_settle=float(np.median(tt)), **surv)
    print(f"M1 = {M1:g}, r/r_H = {frac}: C+ {row['frac_Cplus']:.3f}  C- {row['frac_Cminus']:.3f}  still wandering at 40 000: "
          f"{row['frac_wandering_t40000']:.3f} | survival P(T > 1e3, 2.5e3, 1e4, 2e4) = {surv['surv_t1000']:.3f}, {surv['surv_t2500']:.3f}, "
          f"{surv['surv_t10000']:.3f}, {surv['surv_t20000']:.3f} | tail mean lifetime {tau:.0f} [{time.time() - t:.0f} s]", flush=True)
    save([row], "life", ["M1", "r_over_rH"])
    np.save(f"{OUT}/life_times_M1_{M1:g}.npy", R)


def lim(i, tmin):
    p, M1, frac, rH = point(i)
    t = time.time()
    o = estimate_refined([p], fibonacci_sphere(1024), "cpu", np.float64, n_rounds=3, n_best=8, n_local=32, t_min=tmin, **KW)
    row = dict(M1=M1, r_over_rH=frac, r=p.r, t_min=tmin, t_max=float(o["t_max"][0]), LIM=float(o["LIM"][0]),
               LIM_global=float(o["LIM_global"][0]), undecided=int(o["undecided_total"][0]), seconds=time.time() - t,
               best_dir_A=o["best_dir"][0, 0], best_dir_B=o["best_dir"][0, 1], best_dir_C=o["best_dir"][0, 2])
    print(f"M1 = {M1:g}, r/r_H = {frac}: t_min {tmin:g}: LIM {row['LIM']:.6f} (global {row['LIM_global']:.6f}), "
          f"undecided {row['undecided']} [{row['seconds']:.0f} s]", flush=True)
    save([row], "lim", ["M1", "r_over_rH", "t_min"])


def hz(i):
    p, M1, frac, rH = point(i)
    d = pd.read_csv(f"{OUT}/lim.csv"); d = d[(d.M1 == M1) & np.isclose(d.r_over_rH, frac)].sort_values("t_min")
    row = d.iloc[-1]; u = np.array([row.best_dir_A, row.best_dir_B, row.best_dir_C]); u /= np.linalg.norm(u)
    D = np.vstack([u, _cone(u, 16, 0.1, np.random.default_rng(3))])
    rows = []
    for tm in (2500.0, 10000.0, 20000.0, 40000.0, 80000.0):
        t = time.time(); L = float(estimate([p], D, "cpu", np.float64, t_min=tm, **KW)["LIM"][0])
        rows.append(dict(M1=M1, r_over_rH=frac, t_min=tm, LIM_17dirs=L, from_lim_t_min=row.t_min, seconds=time.time() - t))
    print(f"M1 = {M1:g}, r/r_H = {frac}: worst directions (from t_min {row.t_min:g}) at t_min 2.5e3 / 1e4 / 2e4 / 4e4 / 8e4: "
          + " / ".join(f"{x['LIM_17dirs']:.6f}" for x in rows), flush=True)
    save(rows, "hz", ["M1", "r_over_rH", "t_min"])


def _best(i):
    p, M1, frac, rH = point(i)
    d = pd.read_csv(f"{OUT}/lim.csv"); d = d[(d.M1 == M1) & np.isclose(d.r_over_rH, frac)].sort_values("t_min")
    row = d.iloc[-1]; u = np.array([row.best_dir_A, row.best_dir_B, row.best_dir_C])
    return p, M1, frac, row, u / np.linalg.norm(u)


def cert(i, T=100000.0):
    sys.path.insert(0, "scripts")
    from boundary_certificate import converges, pair_bound
    p, M1, frac, row, u = _best(i); xe = convective_point(p); v = p.vector()
    o = estimate([p], u[None, :], "cpu", np.float64, t_min=row.t_min, **KW)
    esc = float(o["esc"][0, 0]); res = dict(M1=M1, r_over_rH=frac, t_min_ref=row.t_min, LIM=row.LIM, esc_best_dir=esc)
    for dt in (5e-4, 1e-3):
        lo, hi = 0.98 * esc, 1.02 * esc
        ok = converges(xe + lo * u, v, xe, dt, T) and not converges(xe + hi * u, v, xe, dt, T)
        if not ok:
            res[f"cert_dt{dt:g}"] = np.nan; print(f"M1 = {M1:g}: bracket failed at dt {dt:g} (esc {esc:.6f})", flush=True); continue
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if converges(xe + mid * u, v, xe, dt, T): lo = mid
            else: hi = mid
        c, tb = pair_bound(xe + lo * u, xe + hi * u, v, xe, dt, T, 1e-4)
        res[f"cert_dt{dt:g}"] = c; res[f"t_closest_dt{dt:g}"] = tb
    c = res.get("cert_dt0.0005", np.nan); res["LIM_minus_cert_pct"] = 100 * (row.LIM - c) / c
    print(f"M1 = {M1:g}, r/r_H = {frac}: LIM {row.LIM:.6f} (t_min {row.t_min:g}) | certificate dt 5e-4 {c:.6f}, dt 1e-3 "
          f"{res.get('cert_dt0.001', np.nan):.6f} | (LIM - cert)/cert {res['LIM_minus_cert_pct']:+.2e} %", flush=True)
    save([res], "cert", ["M1", "r_over_rH"])


def ball(i, n=1000, T=100000.0):
    sys.path.insert(0, "scripts")
    from audit_targets import many, unit
    p, M1, frac, row, u = _best(i); xe = convective_point(p); v = p.vector(); L = row.LIM
    rng = np.random.default_rng(7); h = n // 2
    rad = np.r_[np.full(h, 0.999), rng.uniform(0, 1, h) ** (1 / 3) * 0.999] * L
    t = time.time(); B = many(xe + rad[:, None] * unit(2 * h, rng), v, xe, 0.002, T, True)
    bad = int(np.sum(B[:, 0] >= 1e-6))
    print(f"M1 = {M1:g}, r/r_H = {frac}: ball 0.999 x {L:.6f}: {bad} of {2 * h} starts not settled on C+ by t = {T:g} [{time.time() - t:.0f} s]", flush=True)
    save([dict(M1=M1, r_over_rH=frac, LIM=L, n=2 * h, n_not_settled=bad, T=T)], "ball", ["M1", "r_over_rH"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    part, i = sys.argv[1], int(sys.argv[2])
    if part == "lim": lim(i, float(sys.argv[3]))
    else: {"life": life, "hz": hz, "cert": cert, "ball": ball}[part](i)
