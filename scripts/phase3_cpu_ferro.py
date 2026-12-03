"""Phase 3, CPU arm on the Mac: (1) same runs as the T4 notebook (256 dirs, FP32/FP64,
global pass) for timing; (2) validated ferro targets: 1024 dirs + 3 refinement rounds, FP64.
Writes data/phase3/cpu_ferro_timing.csv and data/phase3/ferro_validated.csv."""
import csv, os, platform, time
import numpy as np
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere

r_vals = np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 2)
params = [Params(r=r) for r in r_vals]
ref = np.loadtxt("data/phase2/reference_ferro.csv", delimiter=",", skiprows=1)[:, 1]

for ft in (np.float32, np.float64):   # JIT warm-up
    estimate(params[:1], fibonacci_sphere(8), "cpu", ft, t_min=10, horizon_factor=0)

rows = []
for ft in (np.float32, np.float64):
    t = time.time()
    out = estimate(params, fibonacci_sphere(256), "cpu", ft)
    el = time.time() - t
    err = 100 * (out["LIM"] - ref) / ref
    rows.append((256, np.dtype(ft).name, el, el / len(params), err.mean(), err.max(), err.min(), int((out["undecided"] > 0).sum())))
    print(rows[-1], flush=True)
with open("data/phase3/cpu_ferro_timing.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n_dirs", "precision", "total_s", "s_per_point", "mean_err_pct_vs_ref", "max_err_pct", "min_err_pct", "rays_undecided"])
    w.writerows(rows)
    w.writerow([f"# {platform.machine()} {platform.processor()} cores={os.cpu_count()}"])

t = time.time()
o = estimate_refined(params, fibonacci_sphere(1024), "cpu", np.float64, n_rounds=3, n_best=8, n_local=32)
print("validated run", time.time() - t, "s", flush=True)
with open("data/phase3/ferro_validated.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["r", "LIM_validated", "LIM_global_1024", "LIM_ref_300rays", "undecided", "best_dir_A", "best_dir_B", "best_dir_C"])
    for i, r in enumerate(r_vals):
        w.writerow([r, o["LIM"][i], o["LIM_global"][i], ref[i], int(o["undecided_total"][i]), *o["best_dir"][i]])
print(np.c_[r_vals, o["LIM_rounds"].T, ref])
