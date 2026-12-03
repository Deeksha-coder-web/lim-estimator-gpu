"""Paper A: LIM vs basin stability (eps = +1, M1 = 20, r = 7.8 ... 8.9).

Basin stability BS(C+) = fraction of uniformly sampled starts in a fixed box that settle on C+
(Menck et al. 2013). The box is the same at every r and contains the chaotic attractor:
A, B in [-15, 15], C in [-5, 25]. 8000 starts (seeded), the estimator's classifier and horizon
(dt = 0.005, tolerance 0.05, t_max = max(250, 4 ln100 / |Re lambda|)). Starts still undecided at the
horizon are on the chaotic attractor (the whole window is a coexistence window).

The point for the paper: BS is a volume fraction and LIM a worst-case radius; they need not move
together. Writes data/paper/basin_stability.csv.
    NUMBA_NUM_THREADS=4 .venv/bin/python scripts/paper_basin_stability.py"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from ferro.model import Params, convective_point, eigenvalues
from presentation_epsminus_compute import fates

OUT = "data/paper"
LO, HI, N = np.array([-15.0, -15.0, -5.0]), np.array([15.0, 15.0, 25.0]), 8000


def main():
    os.makedirs(OUT, exist_ok=True)
    val = pd.read_csv("data/phase3/ferro_validated.csv")
    X = LO + (HI - LO) * np.random.default_rng(7).random((N, 3))
    rows = []
    for r, L in zip(val.r, val.LIM_validated):
        p = Params(r=r); xe = convective_point(p); v = p.vector()
        decay = abs(np.max(eigenvalues(xe, p).real)); T = max(250.0, 4 * math.log(100) / decay)
        t = time.time()
        code, _ = fates(X, v, xe, 0.005, int(math.ceil(T / 0.005)), 0.05, 1e6)
        bs = [np.mean(code == k) for k in (1, 2, 0)]
        rows.append(dict(r=r, LIM=L, BS_Cplus=bs[0], BS_Cminus=bs[1], BS_chaotic=bs[2],
                         BS_Cplus_se=math.sqrt(bs[0] * (1 - bs[0]) / N)))
        print(f"r = {r:.1f}: LIM {L:.3f} | BS C+ {bs[0]:.4f}  C- {bs[1]:.4f}  chaotic {bs[2]:.4f}  ({time.time() - t:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/basin_stability.csv", index=False)


if __name__ == "__main__":
    main()
