# Phase 2 — DynIn baseline (MATLAB)

The baseline is DynIn v1.1.0 (Habib, GPL-3), at `external/DynIn/DynIn_v1.1.0`, cloned from GitHub. On top of it sits our implementation of the Szabó & Habib (2026) predictor-corrector continuation, Algorithm 1. Their continuation code is not public.

```
matlab/
  lorenz/        sistema.m, sys_solver.m   (from your DynIn_Lorenz_Prototype; unchanged, correct)
                 main_lorenz.m             (corrected prototype: one parameter point, 10 repeats)
                 main_lorenz_continuation.m (r-sweep: classical DynIn vs continuation)
  ferro/         sistema.m, sys_solver.m, xe_convective.m, main_ferro_continuation.m
  continuation/  compute_LIM_FP_cont.m     (DynIn's compute_LIM_FP + 3 marked additions)
                 continue_LIM_FP.m          (Algorithm 1, fixed points)
                 classify_trajectory.m      (phase-I trajectory test)
  results/       outputs (.mat and .csv) — send these back
```

## Self-contained scripts (MATLAB Online: drag in, Run)
Each one downloads DynIn, writes its own files into `userpath/glim_*`, and saves CSVs under `results/`.

| script | what | runtime |
|---|---|---|
| `run_phase2_checks.m` | DynIn sanity checks: Lorenz, ferro iterations, Duffing F = 0.1 | ~15 min |
| `run_ferro_baseline.m` | ferro window, classical vs continuation, 100/300/1000 it, 3 seeds | ~25 min |
| `run_duffing.m` | forced Duffing INR/IR, classical vs continuation (Szabó–Habib Table 3) | ~1 h |
| `run_duffing_v2.m` | forced Duffing re-run with the fixed phase I, the paper's protocol (20/40/100 it, 10 seeds) and critical points saved; resumable (re-run continues where it stopped). Grade with `scripts/grade_duffing_paperstyle.py --verify` | ~35 min per seed, ~6 h for 10 |
| `run_ferro_critpoints.m` | DynIn critical points, ferro (validity check, PHASE2_FINDINGS §7) | ~3 min |
| `run_critpoints.m` | DynIn critical points, Lorenz + Duffing (same check) | ~20–25 min |

Critical points are checked with `scripts/verify_critpoints.py {ferro|lorenz|duffing} <csv>`.

## Run order

**Desktop MATLAB is preferred over MATLAB Online.** The timing table needs fixed, known hardware, and each script prints `version`, `computer` and the core count.

1. **`lorenz/main_lorenz.m`** — a single point (r = 24.5), 10 repeats. It checks the setup and measures the cost of one DynIn run.
   - Expected: LIM at or slightly above the Python reference (below).
   - Check that `which sys_solver` prints the `lorenz/` folder.
2. **`lorenz/main_lorenz_continuation.m`** — 13 values of r × {classical, continuation} × {20, 100} iterations × 3 seeds.
   - Start it only after step 1 tells you the per-run cost. At about 1 minute per run, it takes about 2.5 hours.
3. **`ferro/main_ferro_continuation.m`** — the same comparison on the ferroconvection model (ε = +1, M1 = 20).
   - It asserts that the equilibrium matches the Python model before running.

## What was in the zips

- **`scratch_dynin/Starter.zip`** is DynIn's own Unforced-Duffing live script, run in your MATLAB.
  - It gives **LIM = 0.7761**, against Habib (2021)'s exact value of 0.7683. That's +1%, which is expected because DynIn's estimate is an upper bound.
  - So the toolbox runs correctly in your MATLAB.
- **`DynIn_Lorenz_Prototype.zip`**:
  - `sistema.m` and `sys_solver.m` are correct, and so is the C+ formula.
  - The `compute_LIM_FP` settings needed the corrections below.

## Corrections to `main_lorenz.m`

| Setting | Prototype | Corrected | Why |
|---|---|---|---|
| Box / `discr` | ±30, 101 cells | ±10, 701 cells | 101 cells over 60 units makes cells 0.59 wide. DynIn marks a 3×3×3 block around C+ as "converging" (about ±0.9) and labels any trajectory touching a converging cell as converging. Coarse cells straddle the basin boundary. Now cells are 0.029 wide and the block is ±0.04. |
| `rep_periodic`, `rep_fix_point` | defaults 10, 40 | 1e9 (off) | At r = 24.5, C+ barely attracts (Re λ = −0.0072). Converging trajectories spiral in over about 500 loops and revisit cells more than 10 times, so DynIn would declare a "new periodic orbit" and count them as diverging. The other attractors all lie outside the box, so these tests aren't needed. |
| `tfinal` | 1000 | 2000 | Decay from the LIM (~2) into the converging block takes about 600 time units. |
| `check_equilibrium` | 1 | 0 | C+ is exact; DynIn's equilibrium search is unnecessary. |
| `number_of_steps` | 30 | 100 | Matches Szabó & Habib (2026), Table 2. |
| `plot_results` | 1 | 0 | Plotting at every step distorts the timings. |
| repeats | 1 | 10, with `rng(k)` | DynIn is randomised; the paper averages 10 runs. |
| `addpath('../functions')` | relative to the cwd | from the script's own location | Also runs `which sys_solver` so the local solver is used. |

## Python reference (ground truth)

`ferro/lim_reference.py` marches each ray outward, then bisects (25 steps), in FP64 with RK4 (dt = 0.005). It uses the isotropic norm. A trajectory counts as converged once it enters a ball of radius 0.05 around C+. Undecided trajectories count as escapes.

| case | rays | LIM_ref |
|---|---|---|
| Lorenz r = 24.5 | 200 | 2.0445 |
| Lorenz r = 24.5 | 1000 | **2.0275** (upper bound tightens with more rays) |

**Lesson for both codes:**
- A first reference run used a 0.01 ball and t ≤ 600. Slowly converging trajectories then timed out, counted as escapes, and gave a false LIM of 0.69.
- Near the Hopf point, the LIM is very sensitive to the convergence horizon.

## Choices where the paper is not explicit (documented in `continue_LIM_FP.m`)

1. **Phase I step:** the 10% distance increase compounds, x₀ = x_e + (p_prev − x_e)·1.1^k, for at most 10 attempts.
2. **Phase II extrapolation:** an interpolating polynomial through the last ≤ 4 LIM values (cubic with 4 points).
3. **Cell sets:** phase-I trajectories are not added to DynIn's cell sets. Each parameter value starts with fresh cells, as in Algorithm 1.
4. **Single solution:** only one solution is continued. The paper's "reclassify other solutions' cells as divergent" is not needed, because the other attractors lie outside the box.
