"""Grade the DynIn round-2 CSVs (matlab/run_dynin_benchmark_cases.m) against our references.

    .venv/bin/python scripts/grade_dynin_cases.py <folder with dynin_<case>.csv> [output folder]

Cases M1_0_lorenz, M1_5, M1_50: targets = data/paper/cases/ref_<case>.csv (FP64 1024 + refinement); a target
counts as certified when its boundary-pair certificate agrees (|ref - cert| / cert < 1e-3 %) and its ball check
has 0 starts not settled (data/paper/cases/cert_*.csv, ball_*.csv).
Case M1_20_dense (111 values): certified targets at the 12 grid values r = 7.8, 7.9, ..., 8.9
(data/phase3/ferro_validated.csv); at all 111 values also the T4 dense refined curve (an estimator curve, not certified).

Validity (as in paper §5.5): DynIn's critical point (pA, pB, pC) is re-integrated, shortcut-free RK4 to t = 20 000
at dt = 5e-4 and 1e-3, converged = within 1e-6 of C+. A point that converges at both step sizes is not on an
escaping trajectory, so its distance is not a valid upper bound on the LIM ("invalid"); converging at one step
size only is "ambiguous". If the reported LIM differs from |p_crit - C+| (continuation carried over its predicted
radius without finding an escaping trajectory inside it), the value is "unsupported".
Writes data/paper/cases/dynin_graded_<case>.csv and prints a summary per (continuation, iterations)."""
import os, sys
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point
from boundary_certificate import converges

OUT = "data/paper/cases"
M1S = {"M1_0_lorenz": 0.0, "M1_5": 5.0, "M1_50": 50.0, "M1_20_dense": 20.0}


@njit(parallel=True, cache=True)
def converges_many(X, V, XE, dt, T):
    out = np.zeros(X.shape[0], np.bool_)
    for i in prange(X.shape[0]):
        out[i] = converges((X[i, 0], X[i, 1], X[i, 2]), V[i], XE[i], dt, T)
    return out


def targets(case, r):
    if case == "M1_20_dense":
        val = pd.read_csv("data/phase3/ferro_validated.csv")
        dn = np.load("data/phase3/lim_dense_refined_d.npy")
        t_curve = np.array([dn[np.argmin(np.abs(dn[:, 0] - x)), 1] for x in r])
        cert = np.array([val.LIM_validated[np.isclose(val.r, x, atol=1e-9)].iloc[0] if np.isclose(val.r, x, atol=1e-9).any()
                         else np.nan for x in r])
        return cert, t_curve
    ref = pd.read_csv(f"{OUT}/ref_{case}.csv")
    ok = pd.Series(False, index=ref.index)
    if os.path.exists(f"{OUT}/cert_{case}.csv") and os.path.exists(f"{OUT}/ball_{case}.csv"):
        c = pd.read_csv(f"{OUT}/cert_{case}.csv"); b = pd.read_csv(f"{OUT}/ball_{case}.csv")
        good = set(c.r[c.ref_minus_cert_pct.abs() < 1e-3].round(6)) & set(b.r[b.n_not_settled == 0].round(6))
        ok = ref.r.round(6).isin(good)
    lut = dict(zip(ref.r.round(6), np.where(ok, ref.LIM_ref, np.nan)))
    lut_any = dict(zip(ref.r.round(6), ref.LIM_ref))
    return np.array([lut.get(round(x, 6), np.nan) for x in r]), np.array([lut_any.get(round(x, 6), np.nan) for x in r])


def grade(folder, case):
    path = os.path.join(folder, f"dynin_{case}.csv")
    if not os.path.exists(path):
        print(f"{case}: no file {path}"); return
    d = pd.read_csv(path)
    assert (d.M1 == M1S[case]).all(), f"{case}: M1 column does not match"
    ps = [Params(r=float(r), M1=M1S[case]) for r in d.r]
    XE = np.array([convective_point(p) for p in ps]); V = np.array([p.vector() for p in ps])
    X = d[["pA", "pB", "pC"]].to_numpy(float)
    d["dist_p_to_Cplus"] = np.linalg.norm(X - XE, axis=1)
    c1 = converges_many(X, V, XE, 5e-4, 20000.0); c2 = converges_many(X, V, XE, 1e-3, 20000.0)
    d["verdict"] = np.where(c1 & c2, "invalid", np.where(c1 | c2, "ambiguous", "valid"))
    # continuation can report the PREDICTED radius (R = min(found, R_init)) when the run itself finds no escaping
    # trajectory inside it: then LIM < |p_crit - C+| and the value is backed by no trajectory of this run
    d.loc[(d.LIM - d.dist_p_to_Cplus).abs() > 1e-6, "verdict"] = "unsupported"
    d["tgt_certified"], d["tgt_estimator"] = targets(case, d.r.to_numpy(float))
    d["err_cert_pct"] = 100 * (d.LIM / d.tgt_certified - 1)
    d["err_est_pct"] = 100 * (d.LIM / d.tgt_estimator - 1)
    d.to_csv(f"{GRADED}/dynin_graded_{case}.csv", index=False)
    print(f"\n{case}: {len(d)} runs | max |LIM - |p - C+|| = {np.abs(d.LIM - d.dist_p_to_Cplus).max():.2e}")
    print(" cont iters | n   | mean / max |err| vs certified | vs estimator curve | s/value | invalid | unsupported")
    for (cont, it), x in d.groupby(["continuation", "n_iter"]):
        ec, ee = x.err_cert_pct.abs(), x.err_est_pct.abs()
        print(f"  {cont}   {it:5d} | {len(x):3d} | {ec.mean():7.3f} / {ec.max():7.3f} % ({ec.notna().sum():3d} pts) | "
              f"{ee.mean():7.3f} / {ee.max():7.3f} % | {x.time_s.mean():6.2f} | {(x.verdict == 'invalid').sum():3d}     | {(x.verdict == 'unsupported').sum():3d}"
              + (f"  ambiguous {(x.verdict == 'ambiguous').sum()}" if (x.verdict == 'ambiguous').any() else ""))


if __name__ == "__main__":
    folder = sys.argv[1]
    GRADED = sys.argv[2] if len(sys.argv) > 2 else OUT   # optional output folder (for tests)
    os.makedirs(GRADED, exist_ok=True)
    for case in M1S:
        grade(folder, case)
