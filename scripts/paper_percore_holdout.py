"""Hold-out test of the per-core variant chosen on M1 = 20 by the rule fixed in paper_percore_variants.py
(cheapest with worst error < 0.1 %): "refine N16 R2 best1 loc8 b12". Run UNCHANGED on the 18 certified points of
M1 = 0, 5, 50 (data/paper/cases/ref_*.csv, certified by cert_*/ball_*). FP32, production settings, 1 thread.
Also the old one-core baseline (global N64 b25) for comparison. Writes data/paper/percore_holdout.csv."""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
rows = []
estimate([Params()], fibonacci_sphere(4), "cpu", np.float32, **dict(PROD, t_min=10.0, horizon_factor=0.0))
estimate_refined([Params()], fibonacci_sphere(4), "cpu", np.float32, n_rounds=1, n_best=1, n_local=2, **dict(PROD, t_min=10.0, horizon_factor=0.0))
for case in ("M1_0_lorenz", "M1_5", "M1_50"):
    ref = pd.read_csv(f"data/paper/cases/ref_{case}.csv"); ps = [Params(r=r, M1=m) for r, m in zip(ref.r, ref.M1)]
    for name, f in (("chosen: refine N16 R2 best1 loc8 b12", lambda: estimate_refined(ps, fibonacci_sphere(16), "cpu", np.float32, n_rounds=2, n_best=1, n_local=8, n_bisect=12, **PROD)),
                    ("baseline: global N64 b25", lambda: estimate(ps, fibonacci_sphere(64), "cpu", np.float32, **PROD))):
        t = time.time(); L = f()["LIM"]; s = (time.time() - t) / len(ps)
        err = 100 * (L / ref.LIM_ref.to_numpy() - 1)
        for r, l, e in zip(ref.r, L, err):
            rows.append(dict(case=case, variant=name, r=r, LIM=l, err_pct=e, s_per_value=s))
        print(f"{case:12s} {name:38s} {s:.2f} s/value | mean / worst error {np.abs(err).mean():.4f} / {np.abs(err).max():.4f} % (min {err.min():+.4f} %)", flush=True)
pd.DataFrame(rows).to_csv("data/paper/percore_holdout.csv", index=False)
d = pd.DataFrame(rows)
for v, x in d.groupby("variant"):
    print(f"ALL 18 {v}: mean / worst {x.err_pct.abs().mean():.4f} / {x.err_pct.abs().max():.4f} %, {x.groupby('case').s_per_value.first().mean():.2f} s/value")
