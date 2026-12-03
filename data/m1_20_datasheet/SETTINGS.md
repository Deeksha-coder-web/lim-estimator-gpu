# Exact settings

## LIM estimator (`ferro/gpu_lim.py`, `estimate` / `estimate_refined`)
| item | setting |
|---|---|
| LIM definition | min over directions u of min(escape radius along u, closest approach to C+ of any non-converging trajectory met along u) |
| norm / variables | unweighted Euclidean in (A, B, C), Laroze eqs. (16)–(18) scaling |
| starting points | rays from C+ along N unit vectors on a **Fibonacci sphere** (N = 256 for the five-point values). March outward in steps dr until the first non-converging start, then **bisect 25 times** inside that bracket |
| refinement (`estimate_refined`, GPU runs) | 3 rounds; around each of the 8 best directions, 32 new directions uniform in a cone of half-angle 0.3 rad, halved each round |
| integrator | fixed-step RK4, **dt = 0.005** |
| converged | distance to C+ < **0.05** |
| escaped ("divergence test") | distance to the mirror state **C− = (−A*, −B*, C*) < 0.05**, or distance to C+ > r_far. **Not** "A changes sign": that shortcut is wrong for this model, because trajectories that cross A = 0 can still return to C+ |
| undecided (neither by the horizon, e.g. on the chaotic attractor) | counts as non-converging for the march. Its closest approach is used only if, at the horizon, it is farther from C+ than half its start radius (a trajectory still settling slowly is not counted) |
| horizon | t_max = max(t_min, 4 ln100 / \|Re λ_max(C+)\|). The second term is essential near the Hopf point: halving it changed the LIM by 98% |
| t_min | 250 inside a coexistence window (all ε = +1 points); **2 500** for the ε = −1 points below the window (10 000 at r/r_H = 0.970). Every point was checked against a 4x longer horizon |
| cap | r_max (march limit) and r_far (escape radius) |
| scale (M1 = 5 runs, `ferro/scaled.py`) | L0 = LIM from a 32-direction pilot run; dr = L0/60, r_max = 5 L0, r_far = 10 \|C+\| |
| scale (M1 = 20 GPU/CPU timing runs) | dr = 0.05, r_max = 15, r_far = 40 |
| precision | five-point values: **FP64** on CPU. GPU production: **FP32** (agrees with FP64 to ≤ 0.01%; FP64 also timed) |
| GPU launch | one thread per (parameter point, direction); 128 threads per block |

## Certification of the five-point values (`scripts/certify_compare.py`, `scripts/boundary_certificate.py`)
- **Upper bound:**
  - Boundary-pair certificate: along the best direction, bisect a converging / non-converging pair to 1e-12 with shortcut-free RK4 (dt = 1e-3, and 5e-4 at five points), t = 20 000.
  - Plus every non-settling random start found, traced to t = 200 000 with two step sizes.
- **No unsafe region inside:**
  - 1 000 random starts per point inside the ball (half on the 0.999-LIM sphere); all settle on C+.
  - For ε = −1 also 1 000 starts on the 0.997 sphere, and up to 4 000 per sphere from 0.95 to 0.997 where needed.
- **Result:** ε = +1 is certified within 0.1%. ε = −1 is certified within 0.3%, and 0.5% at r/r_H = 0.955 (not one of the five points), where thin strands of C−'s basin reach in.

## Model parameters
- **M1 = 5 values:**
  - ε = +1: r_H = 11.1018215…
  - ε = −1: r_H = 150.157…
  - exact r_H and r values are in the CSV
- **M1 = 20 timing case:** ε = +1, r = 7.8 … 8.9; r_H = 9.0065.

## DynIn baseline (`3_cpu_dynin_baseline/run_ferro_baseline.m`, MATLAB Online R2026a, Linux, single thread)
| item | setting |
|---|---|
| version | DynIn v1.1.0 (GitHub), plus our implementation of the Szabó–Habib (2026) continuation, Algorithm 1 |
| case | ε = +1, M1 = 20, M3 = 1.1, Pr = 10; r = 7.8 … 8.9 (12 points) |
| grid | discr = 701 cells per axis; box = C+ ± 10 in each variable |
| options | type_x0 = 2, automatic = 1, num_of_cell_around_equilibrium = 3, rep_periodic = rep_fix_point = 1e9 (new-solution detection off), weight = [1 1 1], check_equilibrium = 0 |
| horizon | tfinal = max(2 000, 4 ln100 / \|Re λ\|); tolerances 1e-6 |
| iterations / seeds | 100, 300, 1 000; seeds 1–3; classical and continuation |
| timing | **5.1 s/point** for continuation at 1 000 iterations (0.8% mean / 1.7% max error vs certified values). The hardware is unknown: MATLAB Online reports 8 cores, CPU model unknown |
| validity | each DynIn critical point was re-integrated. 58 of 216 values are invalid: the point DynIn treats as escaping actually converges. See the `verdict` column |

## Our timing results (ε = +1, M1 = 20)
| hardware | run | s / point |
|---|---|---|
| Colab T4, FP32 | 12 points, 256 directions | 0.78 |
| Colab T4, FP32 | 111-point sweep, 256 directions | 0.135 |
| Colab T4, FP32 | 111-point sweep + refinement | 0.36 |
| Apple M4, 10 cores, FP32 (AC power) | 12 points, 256 directions | 2.59 |
| DynIn + continuation, 1 core | 12 points, 1 000 iterations | 5.1 |
