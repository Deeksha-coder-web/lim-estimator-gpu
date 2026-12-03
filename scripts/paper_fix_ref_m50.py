"""Fix the one reference that a horizon-check direction beat (M1 = 50, r = 8.003997: 2.528817 < ref 2.528825).
Replays the horizon check's directions exactly (paper_new_cases.horizon, chunk M1_50 0:3, rng seed 3, third cone),
takes the direction with the smallest value as the new best direction, updates ref_M1_50.csv (old value kept in a
column), then re-runs the certificate and the ball check for this point via paper_new_cases."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.gpu_lim import estimate, _cone
import paper_new_cases as nc

case, M1 = "M1_50", 50.0; rs = nc.CASES[case][1][0:3]; target = 8.003997
rng = np.random.default_rng(3)
for r in rs:
    row, u = nc.ref_row(case, r)
    D = np.vstack([u, _cone(u, 16, 0.1, rng)])
    if abs(r - target) < 1e-9:
        break
p = nc.mk(M1, target)
o = estimate([p], D, "cpu", np.float64, r_far=nc.r_far(p), **nc.REF)
s = np.minimum(o["esc"][0], o["close"][0]); k = int(np.argmin(s))
print(f"replayed 17 directions: min {s.min():.6f} (direction {k}), reference was {row.LIM_ref:.6f}")
ref = pd.read_csv(f"{nc.OUT}/ref_{case}.csv"); i = (ref.r - target).abs().idxmin()
if s.min() < ref.loc[i, "LIM_ref"]:
    if "LIM_ref_before_fix" not in ref: ref["LIM_ref_before_fix"] = ref.LIM_ref
    ref.loc[i, "LIM_ref"] = s.min(); ref.loc[i, ["best_dir_A", "best_dir_B", "best_dir_C"]] = D[k] / np.linalg.norm(D[k])
    ref.to_csv(f"{nc.OUT}/ref_{case}.csv", index=False)
    print(f"reference updated: {ref.loc[i, 'LIM_ref_before_fix']:.6f} -> {s.min():.6f}")
nc.cert(case, [target], M1); nc.ball(case, [target], M1)
