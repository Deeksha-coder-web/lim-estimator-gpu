"""Re-integrate DynIn's critical points to test whether the trajectories DynIn
labelled non-converging really fail to converge (PHASE2_FINDINGS.md §7).

    python scripts/verify_critpoints.py lorenz  data/phase2/crit_lorenz.csv
    python scripts/verify_critpoints.py duffing data/phase2/crit_duffing.csv
    python scripts/verify_critpoints.py ferro   data/phase2/dynin_critpoints.csv

Prints one line per row and writes <csv>_verified.csv with a 'valid' column
(1 = the point really does not converge, so DynIn's value is a valid bound).
"""
import math
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, ".")
from ferro import duffing as du
from ferro.model import Params, convective_point


@njit(cache=True)
def lorenz_final(a, b, c, sig, r, bb, q, xa, xb, xc, dt, T):
    for _ in range(int(T / dt)):
        k1a = sig*(b-a)+q*b*c; k1b = r*a-b-a*c; k1c = a*b-bb*c
        a2 = a+.5*dt*k1a; b2 = b+.5*dt*k1b; c2 = c+.5*dt*k1c
        k2a = sig*(b2-a2)+q*b2*c2; k2b = r*a2-b2-a2*c2; k2c = a2*b2-bb*c2
        a3 = a+.5*dt*k2a; b3 = b+.5*dt*k2b; c3 = c+.5*dt*k2c
        k3a = sig*(b3-a3)+q*b3*c3; k3b = r*a3-b3-a3*c3; k3c = a3*b3-bb*c3
        a4 = a+dt*k3a; b4 = b+dt*k3b; c4 = c+dt*k3c
        k4a = sig*(b4-a4)+q*b4*c4; k4b = r*a4-b4-a4*c4; k4c = a4*b4-bb*c4
        a += dt/6*(k1a+2*k2a+2*k3a+k4a); b += dt/6*(k1b+2*k2b+2*k3b+k4b); c += dt/6*(k1c+2*k2c+2*k3c+k4c)
    return math.sqrt((a-xa)**2 + (b-xb)**2 + (c-xc)**2)


def check_fixed_point(d, make_params):
    valid = []
    for _, row in d.iterrows():
        p = make_params(row.r); xe = convective_point(p); v = p.vector()
        dist = [lorenz_final(row.pA, row.pB, row.pC, *v, *xe, dt, 20000.0) for dt in (0.002, 0.001)]
        conv = max(dist) < 1e-3
        valid.append(int(not conv))
        print(f"cont={int(row.continuation)} it={int(row.n_iter):4d} seed={int(row.seed)} r={row.r:.2f} "
              f"DynIn LIM={row.LIM:.4f} -> {'CONVERGES (invalid)' if conv else 'escapes (valid)'}  final d={dist[1]:.1e}", flush=True)
    return valid


def duffing_fate(y, tau, y_orb, F, zeta, om, n_per, n_periods):
    """Advance trajectory and orbit point (same phase) n_periods whole periods.
    n_periods is chosen from the orbit's Floquet multiplier so that a converging
    trajectory ends within 1e-8; anything farther does not converge."""
    y = du.flow(y, tau, n_periods, zeta, F, om, n_per)
    dist = float(np.hypot(*(y - y_orb)))
    return dist < 1e-6, dist, n_periods


def check_duffing(d, zeta=0.05, om=1.1, n_per=400):
    ref = pd.read_csv("data/phase2/duffing_reference.csv")
    ref.columns = ["F", "branch", "ref", "x0", "v0"]
    T = 2 * np.pi / om
    valid, mult = [], {}
    for _, row in d.iterrows():
        o = ref[(np.abs(ref.F - row.F) < 1e-9) & (ref.branch == row.branch)].iloc[0]
        # DynIn samples at t = j T/30: take the orbit point at exactly that phase
        # (flowing to tau with dt = T/n_per would miss it unless n_per is a multiple of 30)
        Ts = T / 30
        J = int(round((row.pt % T) / Ts)) % 30
        tau = J * Ts
        y_orb = du.orbit_phases(np.array([o.x0, o.v0]), zeta, row.F, om, Nt=30, n_per_period=3000)[J]
        key = (round(row.F, 4), int(row.branch))
        if key not in mult:
            _, W = du.strobe_and_jac(np.array([o.x0, o.v0]), 0.0, zeta, row.F, om, 2000)
            mult[key] = float(np.abs(np.linalg.eigvals(W)).max())
        # a start O(1) away from the orbit spends a transient, then shrinks by mu per period
        n_periods = int(max(3000, 3 * np.log(1e-8) / np.log(mult[key])))
        conv, dist, n = duffing_fate(np.array([row.px, row.pv]), tau, y_orb, row.F, zeta, om, n_per, n_periods)
        valid.append(int(not conv))
        print(f"{'INR' if row.branch == 0 else 'IR '} cont={int(row.continuation)} it={int(row.n_iter):3d} seed={int(row.seed)} "
              f"F={row.F:.3f} DynIn LIM={row.LIM:.4f} ref={o.ref:.4f} -> "
              f"{'CONVERGES (invalid)' if conv else 'does not converge (valid)'}  final d={dist:.1e} after {n} periods (|mu|={mult[key]:.4f})", flush=True)
    return valid


if __name__ == "__main__":
    kind, path = sys.argv[1], sys.argv[2]
    d = pd.read_csv(path)
    if kind == "duffing":
        d["valid"] = check_duffing(d)
    elif kind == "lorenz":
        d["valid"] = check_fixed_point(d, lambda r: Params(r=r, Pr=10.0, M1=0.0, V=0.0, k=np.pi / np.sqrt(2)))
    else:
        d["valid"] = check_fixed_point(d, lambda r: Params(r=r))
    d.to_csv(path.replace(".csv", "_verified.csv"), index=False)
    print(f"{int((d.valid == 0).sum())} of {len(d)} DynIn critical points converge (invalid values)")
