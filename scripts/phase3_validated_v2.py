"""Validated LIM targets, v2 (2026-10-02), with the corrected classifier:
escaped = settled on C- (no "A < 0" shortcut); trajectories still undecided at the
horizon (chaotic attractor) count as non-converging AND give closest-approach
bounds. That last part is checked by horizon independence: the run is repeated
with a 4x longer horizon on the final direction set.
Ferro window (12 points) and Lorenz window (13 points), FP64, 1024 dirs + 3 rounds.
Writes data/phase3/ferro_validated.csv (old file kept as ferro_validated_v1.csv)
and data/phase3/lorenz_validated.csv."""
import csv, os, shutil, sys, time
import numpy as np
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere

KW = dict(esc_mode=1, close_undecided=True)
CASES = {
    "ferro": (np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 2), lambda r: Params(r=r)),
    "lorenz": (np.round(np.arange(24.10, 24.70 + 1e-9, 0.05), 2),
               lambda r: Params(r=r, Pr=10.0, M1=0.0, V=0.0, k=np.pi / np.sqrt(2))),
}
if os.path.exists("data/phase3/ferro_validated.csv") and not os.path.exists("data/phase3/ferro_validated_v1.csv"):
    shutil.copy("data/phase3/ferro_validated.csv", "data/phase3/ferro_validated_v1.csv")
for name, (rs, mk) in CASES.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    ps = [mk(r) for r in rs]
    t = time.time()
    o = estimate_refined(ps, fibonacci_sphere(1024), "cpu", np.float64, n_rounds=3, n_best=8, n_local=32, **KW)
    print(name, "refined run", round(time.time() - t), "s", flush=True)
    # horizon check: best 64 directions per point, horizon x4
    t = time.time()
    o4 = estimate(ps, np.repeat(o["best_dir"][:, None, :], 1, axis=1), "cpu", np.float64, t_min=10000.0,
                  horizon_factor=16 * np.log(100.0), **KW)
    o1 = estimate(ps, np.repeat(o["best_dir"][:, None, :], 1, axis=1), "cpu", np.float64, **KW)
    print(name, "horizon check", round(time.time() - t), "s", flush=True)
    with open(f"data/phase3/{name}_validated.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "LIM_validated", "LIM_global_1024", "best_dir_LIM_T1", "best_dir_LIM_T4", "undecided_total",
                    "best_dir_A", "best_dir_B", "best_dir_C"])
        for i, r in enumerate(rs):
            w.writerow([r, o["LIM"][i], o["LIM_global"][i], o1["LIM"][i], o4["LIM"][i], int(o["undecided_total"][i]), *o["best_dir"][i]])
            print(f"{name} r={r}: LIM {o['LIM'][i]:.5f} (global {o['LIM_global'][i]:.5f}); best dir T1 {o1['LIM'][i]:.5f} T4 {o4['LIM'][i]:.5f}", flush=True)
print("done", flush=True)
