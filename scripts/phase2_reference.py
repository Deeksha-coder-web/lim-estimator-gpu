"""Python FP64 reference LIM along the r-sweeps used by the MATLAB baseline.

Writes data/phase2/reference_{lorenz,ferro}.csv with columns r, LIM_ref, min ray escape radius, min escaping-point distance, n rays with undecided.
Same norm (isotropic), convergence ball (0.05) and escape rule as the README.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ferro.lim_reference import fibonacci_sphere, ray_lims  # noqa: E402
from ferro.model import Params, convective_point, eigenvalues  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)
N_RAYS = 300
DIRS = fibonacci_sphere(N_RAYS)

CASES = {
    "lorenz": (np.round(np.arange(24.10, 24.70 + 1e-9, 0.05), 4),
               lambda r: Params(r=r, Pr=10.0, M1=0.0, V=0.0, k=np.pi / np.sqrt(2))),
    "ferro": (np.round(np.arange(7.8, 8.9 + 1e-9, 0.1), 4),
              lambda r: Params(r=r)),  # published sign, M1 = 20, M3 = 1.1, P = 10
}

for name in sys.argv[1:] or list(CASES):
    rs, mk = CASES[name]
    rows = []
    for r in rs:
        p = mk(r)
        xe = convective_point(p)
        # Horizon scaled to the decay rate of C+: near the Hopf point convergence
        # into the 0.05 ball takes ~ln(LIM/0.05)/|Re lambda|; allow 4x that.
        decay = abs(np.max(eigenvalues(xe, p).real))
        t_max = max(2500.0, 4.0 * np.log(100.0) / decay)
        esc, close, und = ray_lims(DIRS, p.vector(), xe, np.ones(3), 15.0, 0.05, 25, 0.005, t_max, 5e-2, 1, 0.0)
        lim = min(esc.min(), close.min())
        rows.append((r, lim, esc.min(), close.min(), int(np.sum(und > 0))))
        print(f"{name} r={r:.2f}: LIM_ref={lim:.4f} (ray escape {esc.min():.4f}, closest escaping point {close.min():.4f}, t_max {t_max:.0f})", flush=True)
    np.savetxt(OUT / f"reference_{name}.csv", np.array(rows), delimiter=",",
               header="r,LIM_ref,min_ray_escape,min_escaping_point,n_rays_with_undecided", comments="")
