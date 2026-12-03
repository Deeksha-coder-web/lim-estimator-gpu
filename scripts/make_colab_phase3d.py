"""Build colab/phase3d_gpu_ferro.ipynb and colab/ferro_gpu.zip (final Phase 3 ferro table)."""
import csv, json, zipfile

val = {round(float(r["r"]), 2): float(r["LIM_validated"]) for r in csv.DictReader(open("data/phase3/ferro_validated.csv"))}
VAL = "{" + ", ".join(f"{r}: {v:.5f}" for r, v in sorted(val.items())) + "}"

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

cells = [
md("""# Phase 3d — GPU LIM estimator, final ferroconvection table

**Before running:** *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
Upload `ferro_gpu.zip` (from `EL/colab/`) when asked. Takes about 10 minutes.

Targets are **validated** values (FP64, 1024 directions + local refinement, on the Mac), computed
with the corrected classifier: escaped = settled on C- (not "A changed sign"); trajectories on the
chaotic attractor count as non-converging (PHASE3_FINDINGS, recheck 2026-10-02)."""),
code("""!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import numba, numpy, platform; print('numba', numba.__version__, '| numpy', numpy.__version__, '| python', platform.python_version())"""),
code("""from google.colab import files
up = files.upload()          # choose ferro_gpu.zip
!unzip -o -q ferro_gpu.zip && ls ferro"""),
code(f"""import time, numpy as np
from numba import cuda
from ferro.model import Params
from ferro.gpu_lim import estimate, estimate_refined
from ferro.lim_reference import fibonacci_sphere
print('CUDA available:', cuda.is_available()); cuda.detect()

r_vals = np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 2)
params = [Params(r=r) for r in r_vals]
VALIDATED = {VAL}
target = np.array([VALIDATED[r] for r in r_vals])
DYNIN_S_PER_POINT = 4.9
PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)   # validated classifier; horizon 250 + 4 ln100/decay (identical per ray to 2500)
rows = []

def report(label, n_dirs, ft, el, n_pts, lim, und, tgt):
    err = 100 * (lim - tgt) / tgt
    rows.append((label, n_dirs, np.dtype(ft).name, el, el / n_pts, err.mean(), np.abs(err).max(), err.min(), und))
    print(f"{{label:9s}} {{n_dirs:5d}} dirs {{np.dtype(ft).name}}: {{el:7.1f}} s total, {{el/n_pts:6.3f}} s/point | "
          f"error vs validated: mean {{err.mean():+.3f}}%  max|.| {{np.abs(err).max():.3f}}%  min {{err.min():+.3f}}% | undecided {{und}}")

for ft in (np.float32, np.float64):   # JIT warm-up
    estimate(params[:1], fibonacci_sphere(8), 'gpu', ft, horizon_factor=0, **dict(PROD, t_min=10))
    estimate_refined(params[:1], fibonacci_sphere(8), 'gpu', ft, n_rounds=1, n_best=1, n_local=4, horizon_factor=0, **dict(PROD, t_min=10))"""),
md("**1. Global pass only** (same as the first run, now against validated targets)."),
code("""for n_dirs, precs in ((256, (np.float32, np.float64)), (1024, (np.float32,)), (4096, (np.float32,))):
    for ft in precs:
        cuda.synchronize(); t = time.time()
        out = estimate(params, fibonacci_sphere(n_dirs), 'gpu', ft, **PROD)
        cuda.synchronize()
        report('global', n_dirs, ft, time.time() - t, len(params), out['LIM'], int(out['undecided'].sum()), target)"""),
md("**2. Global pass + 3 rounds of local refinement** (the production setting)."),
code("""for n_dirs in (256, 1024):
    for ft in (np.float32,):
        cuda.synchronize(); t = time.time()
        out = estimate_refined(params, fibonacci_sphere(n_dirs), 'gpu', ft, n_rounds=3, n_best=8, n_local=32, **PROD)
        cuda.synchronize()
        report('refined', n_dirs, ft, time.time() - t, len(params), out['LIM'], int(out['undecided_total'].sum()), target)"""),
md("""**3. Dense sweep** r = 7.80 … 8.90 in steps of 0.01 (111 points), the way a robustness map is
actually computed. This fills the GPU, so seconds per point should drop a lot. Graded on the 12
points that have validated targets."""),
code("""r_dense = np.round(np.arange(7.80, 8.90 + 1e-9, 0.01), 2)
p_dense = [Params(r=r) for r in r_dense]
on_grid = np.array([np.argmin(np.abs(r_dense - r)) for r in r_vals])
for label, fn in (('dense', lambda: estimate(p_dense, fibonacci_sphere(256), 'gpu', np.float32, **PROD)),
                  ('dense+ref', lambda: estimate_refined(p_dense, fibonacci_sphere(256), 'gpu', np.float32, n_rounds=3, n_best=8, n_local=32, **PROD))):
    cuda.synchronize(); t = time.time(); out = fn(); cuda.synchronize()
    und = int(out.get('undecided_total', out['undecided']).sum())
    report(label, 256, np.float32, time.time() - t, len(r_dense), out['LIM'][on_grid], und, target)
np.save('lim_dense_refined_d.npy', np.c_[r_dense, out['LIM']])"""),
code("""import csv
with open('gpu_ferro_results_d.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run','n_dirs','precision','total_s','s_per_point','mean_err_pct','max_abs_err_pct','min_err_pct','undecided'])
    w.writerows(rows)
print(open('gpu_ferro_results_d.csv').read())
files.download('gpu_ferro_results_d.csv')
files.download('lim_dense_refined_d.npy')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("colab/phase3d_gpu_ferro.ipynb", "w"), indent=1)
with zipfile.ZipFile("colab/ferro_gpu.zip", "w") as z:
    for f in ("__init__.py", "model.py", "dynamics.py", "lim_reference.py", "gpu_lim.py"):
        z.write(f"ferro/{f}")
print("ok")
