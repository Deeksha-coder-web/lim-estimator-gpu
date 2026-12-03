"""Where does the estimator's time go? An instrumented copy of the ray search in ferro/gpu_lim.py
(same march, bisection, classifier and closest-approach rule; FP32 like production; t_min 250,
esc_mode 1, close_undecided) that counts RK4 steps by phase (march / bisection) and by outcome
(returned / escaped / undecided). M1 = 20, the 12 benchmark values, 64 Fibonacci directions.
The LIM it returns is checked against ferro.gpu_lim.estimate (must be identical).
Writes data/paper/percore_profile.csv."""
import math, sys
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, ".")
from ferro.model import Params, convective_point, eigenvalues
from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere

F = np.float32
HALF, SIXTH, TWO = F(0.5), F(1.0 / 6.0), F(2.0)


@njit(cache=True)
def classify(a, b, c, xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far):
    da, db, dc = a - xa, b - xb, c - xc
    dmin = math.sqrt(da * da + db * db + dc * dc)
    for k in range(n_steps):
        k1a = sig * (b - a) + q * b * c; k1b = r * a - b - a * c; k1c = a * b - bb * c
        a2 = a + HALF * dt * k1a; b2 = b + HALF * dt * k1b; c2 = c + HALF * dt * k1c
        k2a = sig * (b2 - a2) + q * b2 * c2; k2b = r * a2 - b2 - a2 * c2; k2c = a2 * b2 - bb * c2
        a3 = a + HALF * dt * k2a; b3 = b + HALF * dt * k2b; c3 = c + HALF * dt * k2c
        k3a = sig * (b3 - a3) + q * b3 * c3; k3b = r * a3 - b3 - a3 * c3; k3c = a3 * b3 - bb * c3
        a4 = a + dt * k3a; b4 = b + dt * k3b; c4 = c + dt * k3c
        k4a = sig * (b4 - a4) + q * b4 * c4; k4b = r * a4 - b4 - a4 * c4; k4c = a4 * b4 - bb * c4
        a = a + SIXTH * dt * (k1a + TWO * k2a + TWO * k3a + k4a)
        b = b + SIXTH * dt * (k1b + TWO * k2b + TWO * k3b + k4b)
        c = c + SIXTH * dt * (k1c + TWO * k2c + TWO * k3c + k4c)
        da, db, dc = a - xa, b - xb, c - xc
        d = math.sqrt(da * da + db * db + dc * dc)
        if d < dmin: dmin = d
        if d < conv_tol: return 1, dmin, d, k + 1
        if d > r_far: return 0, dmin, d, k + 1
        ma, mb, mc = a + xa, b + xb, c - xc
        if ma * ma + mb * mb + mc * mc < conv_tol * conv_tol: return 0, dmin, d, k + 1
    return -1, dmin, d, n_steps


@njit(cache=True)
def ray(xa, xb, xc, ua, ub, uc, sig, r, bb, q, dt, n_steps, conv_tol, r_far, dr, r_max, n_bisect, cnt):
    """cnt[phase*3 + outcome]: steps; cnt[6 + phase*3 + outcome]: starts. phase 0 march, 1 bisection;
    outcome 0 returned, 1 escaped, 2 undecided."""
    lo = F(0.0); hi = F(-1.0); close = F(1e30); rad = dr
    while rad <= r_max:
        code, dm, de, ns = classify(xa + rad * ua, xb + rad * ub, xc + rad * uc, xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far)
        o = 0 if code == 1 else (1 if code == 0 else 2)
        cnt[o] += ns; cnt[6 + o] += 1
        if code != 1:
            if (code == 0 or de > HALF * rad) and dm < close: close = dm
            hi = rad; break
        lo = rad; rad += dr
    if hi < 0:
        return F(1e30), close
    for _ in range(n_bisect):
        mid = HALF * (lo + hi)
        code, dm, de, ns = classify(xa + mid * ua, xb + mid * ub, xc + mid * uc, xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far)
        o = 0 if code == 1 else (1 if code == 0 else 2)
        cnt[3 + o] += ns; cnt[9 + o] += 1
        if code == 1: lo = mid
        else:
            hi = mid
            if (code == 0 or de > HALF * mid) and dm < close: close = dm
    return hi, close


@njit(parallel=True, cache=True)
def run(XE, P, D, nstep, dt, conv_tol, r_far, dr, r_max, n_bisect, out, cnt):
    for j in prange(D.shape[0]):
        e, c = ray(XE[0], XE[1], XE[2], D[j, 0], D[j, 1], D[j, 2], P[0], P[1], P[2], P[3], dt, nstep, conv_tol, r_far, dr, r_max, n_bisect, cnt[j])
        out[j] = min(e, c)


if __name__ == "__main__":
    D = fibonacci_sphere(64).astype(F)
    rows = []
    for r in np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 2):
        p = Params(r=r); xe = convective_point(p)
        T = max(250.0, 4 * math.log(100) / abs(np.max(eigenvalues(xe, p).real)))
        nstep = int(math.ceil(T / 0.005))
        out = np.zeros(64, F); cnt = np.zeros((64, 12), np.int64)
        run(xe.astype(F), p.vector().astype(F), D, nstep, F(0.005), F(0.05), F(40.0), F(0.05), F(15.0), 25, out, cnt)
        ref = estimate([p], D, "cpu", np.float32, esc_mode=1, close_undecided=True, t_min=250.0)["LIM"][0]
        s = cnt.sum(axis=0)
        row = dict(r=r, LIM=float(out.min()), LIM_estimate=float(ref), total_steps=int(s[:6].sum()))
        for ph, phn in enumerate(("march", "bisect")):
            for o, on in enumerate(("ret", "esc", "und")):
                row[f"steps_{phn}_{on}"] = int(s[ph * 3 + o]); row[f"starts_{phn}_{on}"] = int(s[6 + ph * 3 + o])
        rows.append(row)
        f = lambda k: 100 * row[k] / row["total_steps"]
        print(f"r = {r}: LIM {row['LIM']:.6f} (estimate() {ref:.6f}) | steps: march ret {f('steps_march_ret'):4.1f} % esc {f('steps_march_esc'):4.1f} % "
              f"und {f('steps_march_und'):4.1f} % | bisect ret {f('steps_bisect_ret'):4.1f} % esc {f('steps_bisect_esc'):4.1f} % und {f('steps_bisect_und'):4.1f} % "
              f"| march starts/ray {(row['starts_march_ret'] + row['starts_march_esc'] + row['starts_march_und']) / 64:.0f}", flush=True)
    d = pd.DataFrame(rows); d.to_csv("data/paper/percore_profile.csv", index=False)
    tot = d.filter(like="steps_").sum() / d.total_steps.sum() * 100
    print("all 12 values, share of steps (%):\n" + tot.round(1).to_string())
