"""CPU arm (Mac M4) on the same runs as the T4 notebook, production settings:
corrected classifier (esc_mode=1, close_undecided=True) and horizon t_min = 250 with the
4 ln100 / decay term (identical per-ray results to t_min = 2500, data/phase3/horizon_test.log).
Writes data/phase3/cpu_ferro_timing_v2.csv and data/phase3/lim_dense_refined_cpu.npy."""
import csv, os, platform, subprocess, time
import numpy as np
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere

val = np.loadtxt("data/phase3/ferro_validated.csv", delimiter=",", skiprows=1, usecols=(0, 1))
r_vals = val[:, 0]; target = val[:, 1]
params = [Params(r=r) for r in r_vals]
PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
rows = []

def report(label, n_dirs, ft, el, n_pts, lim, und, tgt):
    err = 100 * (lim - tgt) / tgt
    rows.append((label, n_dirs, np.dtype(ft).name, el, el / n_pts, err.mean(), np.abs(err).max(), err.min(), und))
    print(rows[-1], flush=True)

for ft in (np.float32, np.float64):
    estimate(params[:1], fibonacci_sphere(8), "cpu", ft, horizon_factor=0, esc_mode=1, close_undecided=True, t_min=10)

for ft in (np.float32, np.float64):
    t = time.time(); o = estimate(params, fibonacci_sphere(256), "cpu", ft, **PROD)
    report("global", 256, ft, time.time() - t, 12, o["LIM"], int(o["undecided"].sum()), target)
t = time.time(); o = estimate_refined(params, fibonacci_sphere(256), "cpu", np.float32, n_rounds=3, n_best=8, n_local=32, **PROD)
report("refined", 256, np.float32, time.time() - t, 12, o["LIM"], int(o["undecided_total"].sum()), target)

r_dense = np.round(np.arange(7.80, 8.90 + 1e-9, 0.01), 2)
p_dense = [Params(r=r) for r in r_dense]
on_grid = np.array([np.argmin(np.abs(r_dense - r)) for r in r_vals])
t = time.time(); o = estimate(p_dense, fibonacci_sphere(256), "cpu", np.float32, **PROD)
report("dense", 256, np.float32, time.time() - t, len(r_dense), o["LIM"][on_grid], int(o["undecided"].sum()), target)
t = time.time(); o = estimate_refined(p_dense, fibonacci_sphere(256), "cpu", np.float32, n_rounds=3, n_best=8, n_local=32, **PROD)
report("dense+ref", 256, np.float32, time.time() - t, len(r_dense), o["LIM"][on_grid], int(o["undecided_total"].sum()), target)
np.save("data/phase3/lim_dense_refined_cpu.npy", np.c_[r_dense, o["LIM"]])

with open("data/phase3/cpu_ferro_timing_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "n_dirs", "precision", "total_s", "s_per_point", "mean_err_pct", "max_abs_err_pct", "min_err_pct", "undecided"])
    w.writerows(rows)
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.split("\n")[0]
    lpm = [l for l in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.split("\n") if "lowpowermode" in l]
    w.writerow([f"# Apple M4 {os.cpu_count()} cores; {power.strip()}; {lpm[0].strip() if lpm else ''}"])
print("done", flush=True)
