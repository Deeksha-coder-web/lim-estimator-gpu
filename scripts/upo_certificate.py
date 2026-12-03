"""Rigorous upper bound on the LIM of C+ from the unstable periodic orbit (UPO)
that surrounds it (subcritical Hopf at r_H = 9.0065). Points on the UPO never
converge to C+, so LIM <= d_UPO = min over the orbit of |x - C+|.
Branch from ferro/continuation.py, corrected at each target r by Newton on
(x0, T) with a phase condition, then sampled at dt = 1e-4."""
import csv, sys
import numpy as np
sys.path.insert(0, ".")
from ferro.model import Params, convective_point, rhs
from ferro.continuation import continue_upo, flow_monodromy
from ferro.dynamics import integrate


def correct_at_r(x0, T, p, tol=1e-11, maxit=30):
    v = p.vector(); x_ref = x0.copy(); f_ref = rhs(x_ref, v)
    for _ in range(maxit):
        n = max(2000, int(T / 1e-3))
        y, M = flow_monodromy(x0, v, T, n)
        F = np.r_[y - x0, (x0 - x_ref) @ f_ref]
        if np.linalg.norm(F) < tol:
            return x0, T
        J = np.zeros((4, 4)); J[:3, :3] = M - np.eye(3); J[:3, 3] = rhs(y, v); J[3, :3] = f_ref
        d = np.linalg.solve(J, -F); x0 = x0 + d[:3]; T = T + d[3]
    raise RuntimeError("Newton did not converge")


base = Params(r=8.4)
branch = continue_upo(base, T_max=60.0)
rs_branch = np.array([b.r for b in branch])
val = np.genfromtxt("data/phase3/ferro_validated.csv", delimiter=",", names=True)
rows = []
print(" r    | LIM validated | d_UPO (bound) | (LIM - d_UPO)/d_UPO | UPO period")
for r in val["r"]:
    k = int(np.argmin(np.abs(rs_branch - r)))
    p = base.with_(r=float(r)); xe = convective_point(p)
    x0, T = correct_at_r(branch[k].x0.copy(), branch[k].T, p)
    n = int(T / 1e-4)
    X = integrate(x0, p.vector(), T / n, n, 1)
    d_upo = np.min(np.linalg.norm(X - xe, axis=1))
    L = val["LIM_validated"][val["r"] == r][0]
    rows.append((r, L, d_upo, T))
    print(f"{r:.2f} | {L:.5f}       | {d_upo:.5f}       | {100*(L-d_upo)/d_upo:+.4f}%           | {T:.3f}", flush=True)
with open("data/phase3/ferro_upo_certificate.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["r", "LIM_validated", "d_UPO", "T_UPO"]); w.writerows(rows)
