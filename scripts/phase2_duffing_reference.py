"""Reference LIM of the stable period-1 in-well orbits of the forced Duffing
oscillator (zeta = 0.05, omega = 1.1) on the F grid of Szabo & Habib (2026), Fig. 7.

DynIn's periodic-orbit definition: Nt = 30 phases; at each phase, the distance in
the (x, v) section from the orbit point to the nearest initial condition that
does not converge to the orbit; LIM = min over phases. Weight = [1 1].

Writes data/phase2/duffing_reference.csv (F, branch, LIM_ref, x0, v0) where
(x0, v0) is the orbit point at phase 0 -- also the xe0 input for MATLAB/DynIn.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ferro.duffing import orbit_phases, section_lims, strobe_and_jac  # noqa: E402

ZETA, OM, NT = 0.05, 1.1, 30
OUT = Path(__file__).resolve().parents[1] / "data" / "phase2"
br = np.load(OUT / "duffing_branch_w1.1.npz")
Fb, yb, mub = br["F"], br["y"], br["mu"]
stable = np.max(np.abs(mub), axis=1) < 1
# split the continuation into the two stable segments (INR from F=0, IR from snA)
seg_id = np.cumsum(np.r_[0, np.diff(stable.astype(int)) != 0])
segments = {}
for s in np.unique(seg_id[stable]):
    m = (seg_id == s) & stable
    name = "INR" if np.min(Fb[m]) < 0.01 else "IR"
    segments[name] = (Fb[m], yb[m])


def orbit_at(F, Fs, ys):
    i = np.argmin(np.abs(Fs - F))
    y = ys[i].copy()
    for _ in range(50):  # Newton on the stroboscopic map at exactly this F
        P, W = strobe_and_jac(y, 0.0, ZETA, F, OM)
        dy = np.linalg.solve(W - np.eye(2), -(P - y))
        y += dy
        if np.linalg.norm(dy) < 1e-12:
            break
    return y


rows = []
F_grid = np.round(np.arange(0.004, 0.2 + 1e-9, 0.004), 4)
for F in F_grid:
    for name, (Fs, ys) in segments.items():
        if not (Fs.min() + 1e-4 <= F <= Fs.max() - 1e-4):
            continue
        t = time.time()
        y0 = orbit_at(F, Fs, ys)
        pts = orbit_phases(y0, ZETA, F, OM, NT, n_per_period=3000)
        lims = section_lims(pts, ZETA, F, OM, NT, 48, 2.5, 0.02, 18, 200, 400, 1e-3)
        lim = lims.min()
        rows.append((F, 0 if name == "INR" else 1, lim, y0[0], y0[1]))
        print(f"F={F:.3f} {name}: LIM_ref={lim:.4f} ({time.time() - t:.0f}s)", flush=True)
        np.savetxt(OUT / "duffing_reference.csv", np.array(rows), delimiter=",",
                   header="F,branch(0=INR;1=IR),LIM_ref,x0,v0", comments="")
