"""Paper A, per-core cost: cheaper search settings for the SAME estimator, screened on the benchmark case
(M1 = 20, the 12 certified values), FP32, one thread (run with NUMBA_NUM_THREADS=1).
The profile (paper_percore_profile.py) shows 57 % of the RK4 steps are spent in the 25 bisections, which
resolve the boundary to 0.05 / 2^25 = 1.5e-9, far below the accuracy that matters. Variants:

  global  N = 16, 32, 64 directions x 25 / 12 / 8 bisections
  refine  small global search + short refinement: N in {8, 16}, rounds in {1, 2, 3}, n_best in {1, 2},
          n_local in {4, 8}, with 25 and 12 bisections

Selection rule (fixed before looking at the hold-out cases): the cheapest variant whose WORST error on the
12 benchmark values is below 0.1 %. It is then run unchanged on the hold-out cases (M1 = 0, 5, 50).
    .venv/bin/python scripts/paper_percore_variants.py global|refine8|refine16 [- reps]
    .venv/bin/python scripts/paper_percore_variants.py single "<variant name>" [reps]     (re-time one variant)
Writes data/paper/percore_variants.csv (rows for other variants kept)."""
import itertools, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
OUT = "data/paper/percore_variants.csv"
VAL = pd.read_csv("data/phase3/ferro_validated.csv")


def variants(kind):
    if kind == "global":
        return {f"global N{n} b{b}": (n, dict(n_bisect=b), None) for n in (16, 32, 64) for b in (25, 12, 8)}
    out = {}
    Ns = {"refine8": (8,), "refine16": (16,)}.get(kind, (8, 16))
    for n, rd, nb, nl, b in itertools.product(Ns, (1, 2, 3), (1, 2), (4, 8), (25, 12)):
        out[f"refine N{n} R{rd} best{nb} loc{nl} b{b}"] = (n, dict(n_bisect=b), dict(n_rounds=rd, n_best=nb, n_local=nl))
    return out


def run(ps, tgt, name, n, kw, ref, reps):
    f = (lambda: estimate(ps, fibonacci_sphere(n), "cpu", np.float32, **PROD, **kw)) if ref is None else \
        (lambda: estimate_refined(ps, fibonacci_sphere(n), "cpu", np.float32, **ref, **PROD, **kw))
    ts = []
    for _ in range(reps):
        t = time.time(); o = f(); ts.append((time.time() - t) / len(ps))
    err = 100 * (o["LIM"] / tgt - 1)
    n_rays = n + (0 if ref is None else ref["n_rounds"] * ref["n_best"] * ref["n_local"])
    return dict(variant=name, n_rays=n_rays, reps=reps, s_per_value_min=min(ts), s_per_value_median=float(np.median(ts)),
                mean_abs_err_pct=float(np.abs(err).mean()), max_abs_err_pct=float(np.abs(err).max()), min_err_pct=float(err.min()),
                threads=os.environ.get("NUMBA_NUM_THREADS", "default"))


def save(rows):
    new = pd.DataFrame(rows)
    if os.path.exists(OUT):
        old = pd.read_csv(OUT); new = pd.concat([old[~old.variant.isin(new.variant)], new])
    new.to_csv(OUT, index=False)


if __name__ == "__main__":
    kind = sys.argv[1]
    ps = [Params(r=r) for r in VAL.r]; tgt = VAL.LIM_validated.to_numpy()
    estimate(ps[:1], fibonacci_sphere(4), "cpu", np.float32, **dict(PROD, t_min=10.0, horizon_factor=0.0))     # compile
    estimate_refined(ps[:1], fibonacci_sphere(4), "cpu", np.float32, n_rounds=1, n_best=1, n_local=2, **dict(PROD, t_min=10.0, horizon_factor=0.0))
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    V = variants(kind) if kind in ("global", "refine8", "refine16") else {**variants("global"), **variants("refine")}
    names = list(V) if kind in ("global", "refine8", "refine16") else [sys.argv[2]]
    rows = []
    for name in names:
        n, kw, ref = V[name]
        rows.append(run(ps, tgt, name, n, kw, ref, reps)); r = rows[-1]
        print(f"{name:32s} rays {r['n_rays']:4d} | {r['s_per_value_min']:.2f} s/value | mean / worst error "
              f"{r['mean_abs_err_pct']:.4f} / {r['max_abs_err_pct']:.4f} % (min {r['min_err_pct']:+.4f} %)", flush=True)
        save(rows)
