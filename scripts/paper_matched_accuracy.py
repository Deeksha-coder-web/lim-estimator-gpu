"""Paper A: cost of the LIM estimator at matched accuracy, single-threaded like DynIn.

The benchmark window (eps = +1, M1 = 20, M3 = 1.1, r = 7.8 ... 8.9, 12 certified values).
The estimator's accuracy is set mainly by the number of directions N. For N = 8 ... 256
(global search, FP32, production classifier, t_min = 250) we record, against the certified LIM:
mean and worst error, and the wall time per value on ONE CPU thread (run with NUMBA_NUM_THREADS=1),
so the comparison with DynIn (MATLAB, single-threaded: 5.10 s per value at 0.81 % mean / 1.74 %
worst error with continuation and 1000 iterations) is per core.

Writes data/paper/matched_accuracy.csv.
    NUMBA_NUM_THREADS=1 .venv/bin/python scripts/paper_matched_accuracy.py"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from numba import get_num_threads
from ferro.model import Params
from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)
OUT = "data/paper"


def main():
    os.makedirs(OUT, exist_ok=True)
    val = pd.read_csv("data/phase3/ferro_validated.csv")
    params = [Params(r=r) for r in val.r]
    target = val.LIM_validated.values
    estimate(params[:1], fibonacci_sphere(4), "cpu", np.float32, **dict(PROD, t_min=10.0, horizon_factor=0.0))  # compile
    rows = []
    for n in (8, 16, 32, 64, 128, 256):
        t = time.time()
        o = estimate(params, fibonacci_sphere(n), "cpu", np.float32, **PROD)
        el = time.time() - t
        err = 100 * (o["LIM"] / target - 1)
        rows.append(dict(n_dirs=n, threads=get_num_threads(), s_per_value=el / len(params),
                         mean_abs_err_pct=np.abs(err).mean(), max_abs_err_pct=np.abs(err).max(),
                         min_err_pct=err.min()))
        print(f"N = {n:4d}: {el / len(params):6.2f} s per value | error mean {np.abs(err).mean():.4f} %  "
              f"worst {np.abs(err).max():.4f} %  (most negative {err.min():+.4f} %)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/matched_accuracy.csv", index=False)


if __name__ == "__main__":
    main()
