"""Phase 1 reproduction data (Laroze et al. 2013) for both magnetic-term signs.

Writes data/phase1/*.npz. Run:  .venv/bin/python scripts/phase1_compute.py [which ...]
which in {hopf, bif, lle_map, coexist}; default: all.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ferro.dynamics import largest_lyapunov_sweep, lyapunov_sweep  # noqa: E402
from ferro.model import PUBLISHED, REDERIVED, Params, hopf_r  # noqa: E402
from ferro.sweeps import classify_coexistence, maxima_sweep, pack, refine_coexistence  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)
Y0 = np.array([0.1, 0.1, 0.1])  # small perturbation of the conduction state
SIGNS = {"published": PUBLISHED, "rederived": REDERIVED}


def hopf():
    M1s = np.linspace(0, 40, 161)
    res = {}
    for name, eps in SIGNS.items():
        rc = []
        for M1 in M1s:
            h = hopf_r(Params(M1=M1, M3=1.1, eps=eps), r_hi=300.0, n=3000)
            rc.append(h[0] if h else np.nan)
        res[name] = np.array(rc)
    np.savez(OUT / "hopf_vs_M1.npz", M1=M1s, **res)
    for name in SIGNS:
        print(f"  {name}: r_c(M1=0,5,10,20) =", res[name][[0, 20, 40, 80]].round(4))


def bif():
    rs = np.round(np.arange(1.0, 120.0 + 1e-9, 0.05), 4)
    data = {"r": rs}
    for name, eps in SIGNS.items():
        P = pack([Params(r=r, M1=20.0, M3=1.1, eps=eps) for r in rs])
        data[f"maxima_{name}"] = maxima_sweep(Y0, P, 0.01, 200_000, 100_000, 300)
        data[f"lle_{name}"] = lyapunov_sweep(Y0, P, 0.01, 100_000, 400_000)
    np.savez(OUT / "bif_M1_20.npz", **data)
    for name in SIGNS:
        lle = data[f"lle_{name}"]
        chaotic = rs[lle > 0.01]
        print(f"  {name}: first r with LLE > 0.01:", chaotic[0] if chaotic.size else None)


def lle_map():
    M1s = np.round(np.arange(0.0, 30.0 + 1e-9, 0.5), 3)
    M3s = np.round(np.arange(0.5, 5.0 + 1e-9, 0.1), 3)
    data = {"M1": M1s, "M3": M3s}
    for name, eps in SIGNS.items():
        P = pack([Params(r=7.8, M1=a, M3=c, eps=eps) for a in M1s for c in M3s])
        data[name] = lyapunov_sweep(Y0, P, 0.01, 50_000, 150_000).reshape(len(M1s), len(M3s))
    np.savez(OUT / "lle_M1_M3_r7.8.npz", **data)


def coexist():
    rs = np.round(np.arange(1.2, 30.0 + 1e-9, 0.2), 3)
    M1s = np.round(np.arange(0.0, 30.0 + 1e-9, 0.5), 3)
    rng = np.random.default_rng(1)
    ics = np.vstack([Y0, rng.uniform([-15, -15, 0], [15, 15, 30], size=(7, 3))])
    data = {"r": rs, "M1": M1s}
    for name, eps in SIGNS.items():
        grid = [Params(r=r, M1=a, M3=1.1, eps=eps) for a in M1s for r in rs]
        stable, frac = classify_coexistence(grid, ics)
        data[f"stable_{name}"] = stable.reshape(len(M1s), len(rs))
        data[f"frac_{name}"] = frac.reshape(len(M1s), len(rs))
    np.savez(OUT / "coexistence_r_M1.npz", **data)


def coexist_refine():
    """Re-test every flagged coexistence cell with t = 2*10^4 (10x the first pass)."""
    d = dict(np.load(OUT / "coexistence_r_M1.npz"))
    rng = np.random.default_rng(1)
    ics = np.vstack([Y0, rng.uniform([-15, -15, 0], [15, 15, 30], size=(7, 3))])
    for name, eps in SIGNS.items():
        flag = d[f"stable_{name}"] & (d[f"frac_{name}"] > 0)
        idx = np.argwhere(flag)
        grid = [Params(r=d["r"][j], M1=d["M1"][i], M3=1.1, eps=eps) for i, j in idx]
        n_off, lle = refine_coexistence(grid, ics)
        off = np.zeros(flag.shape, int)
        lmax = np.full(flag.shape, np.nan)
        off[tuple(idx.T)] = n_off
        lmax[tuple(idx.T)] = lle
        d[f"refined_off_{name}"], d[f"refined_lle_{name}"] = off, lmax
        print(f"  {name}: {len(idx)} flagged -> {(n_off > 0).sum()} still coexisting at t=2e4,"
              f" {(n_off == 0).sum()} were transients")
    np.savez(OUT / "coexistence_r_M1.npz", **d)


def lle_cuts():
    """Laroze Fig. 11: largest LE vs M3 for M1 = 5, 10, 20 at r = 7.8, fine M3 grid, long averaging."""
    M3s = np.round(np.arange(0.5, 5.0 + 1e-9, 0.01), 3)
    data = {"M3": M3s, "M1": np.array([5.0, 10.0, 20.0])}
    for name, eps in SIGNS.items():
        P = pack([Params(r=7.8, M1=a, M3=c, eps=eps) for a in data["M1"] for c in M3s])
        data[name] = largest_lyapunov_sweep(Y0, P, 0.01, 200_000, 1_000_000).reshape(3, len(M3s))
    np.savez(OUT / "lle_cuts_r7.8.npz", **data)
    for k, M1 in enumerate(data["M1"]):
        lle = data["published"][k]
        sw = np.sum(np.diff(np.sign(lle - 0.01)) != 0)
        print(f"  published M1={M1:g}: chaotic fraction {np.mean(lle > 0.01):.2f}, regular/chaotic switches {sw}")


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["hopf", "bif", "lle_map", "coexist"]
    for j in jobs:
        t0 = time.time()
        print(f"[{j}]")
        globals()[j]()
        print(f"  done in {time.time() - t0:.1f}s")
