"""Shortest horizon that changes nothing: for t_min in (2500, 1000, 500, 250), run the
12-point ferro window with 256 directions, FP64, production classifier, and compare
every ray's (escape radius, closest approach) with the t_min = 2500 run."""
import time
import numpy as np
from ferro.model import Params
from ferro.gpu_lim import estimate
from ferro.lim_reference import fibonacci_sphere

r_vals = np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 2)
ps = [Params(r=r) for r in r_vals]
D = fibonacci_sphere(256)
PROD = dict(esc_mode=1, close_undecided=True)
estimate(ps[:1], fibonacci_sphere(8), "cpu", np.float64, t_min=10, horizon_factor=0, **PROD)
ref = None
for t_min in (2500.0, 1000.0, 500.0, 250.0):
    t = time.time(); o = estimate(ps, D, "cpu", np.float64, t_min=t_min, **PROD); el = time.time() - t
    if ref is None:
        ref = o
    de = np.abs(o["esc"] - ref["esc"]) > 1e-9 * np.abs(ref["esc"])
    dc = np.abs(o["close"] - ref["close"]) > 1e-9 * np.abs(ref["close"])
    dl = np.max(np.abs(o["LIM"] - ref["LIM"]) / ref["LIM"]) * 100
    print(f"t_min {t_min:6.0f}: {el:6.1f} s ({el/12:.2f} s/pt) | rays changed: esc {int(de.sum())}, close {int(dc.sum())} of {de.size} "
          f"| max LIM change {dl:.2e}% | horizons {o['t_max'].min():.0f}-{o['t_max'].max():.0f}", flush=True)
