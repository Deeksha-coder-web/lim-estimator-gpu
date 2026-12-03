# Phase 2 findings — DynIn baseline (2026-10-02)

> **Sign:** everything in this file uses the published sign **ε = +1** (Laroze et al. 2013). DynIn was not run for ε = −1. See `README.md` for the status of both signs.

Runs: the user's MATLAB Online (R2026a, Linux, 8 cores, CPU model unknown). DynIn v1.1.0 is single-threaded.
Scripts: `matlab/` (README there). Data: `data/phase2/` and `matlab/results_in*/`.
References: Python FP64, `ferro/lim_reference.py` (ray march + bisection + closest approach of escaping trajectories), `ferro/duffing.py`.

## 1. DynIn works once configured correctly
The user's Lorenz prototype had settings that give wrong LIMs near a Hopf point. Corrections are in `matlab/README.md`:
- **Grid:** cells of 0.59 → 0.029.
- **"New periodic orbit" detection:** switched off. It mislabelled slowly spiralling converging trajectories as escaping.
- **Horizon:** `tfinal` scaled with 1/|Re λ|.

| case | DynIn (100 it.) | reference | note |
|---|---|---|---|
| Unforced Duffing (DynIn example) | 0.7761 | 0.7683 (Habib 2021) | +1% |
| Lorenz r = 24.5 | 2.0415 ± 0.012 | 2.0257 | +0.7% |
| Lorenz r = 24.70, `tfinal` 2000 | 0.05–0.3 | ≈ 0.8 | horizon artifact |
| Lorenz r = 24.70, scaled `tfinal` | 0.81 | — | fixed |
| Forced Duffing INR, F = 0.1 | 0.2541 | 0.2440 | +4.1% |

## 2. Ferroconvection (ε = +1, M1 = 20): accuracy depends on iterations, not grid
- At r = 7.8, refining the grid (701 → 2801 cells) gave identical LIMs.
- More iterations converge to the reference: 100 → +5–7%, 1000 → +0.1–1.7%.
- Deeper bisection (15 vs 5 halvings) barely matters.

**Full window r = 7.8–8.9.** Regraded 2026-10-02 against the *validated* LIM (`data/phase3/ferro_validated.csv`). The original grading used "min over all methods", which included invalid DynIn values (§7). 3 seeds:

| mode | iterations | mean error (signed) | mean \|error\| | max \|error\| | values below validated | s / point |
|---|---|---|---|---|---|---|
| classical | 100 | +4.12% | 4.12% | 7.26% | 0 / 36 | 1.98 |
| classical | 300 | +2.16% | 2.20% | 5.70% | 4 / 36 | 2.78 |
| classical | 1000 | +0.95% | 1.03% | 2.98% | 4 / 36 | 4.70 |
| continuation | 100 | +3.66% | 3.79% | 7.26% | 2 / 36 | 2.44 |
| continuation | 300 | +1.73% | 1.74% | 3.85% | 3 / 36 | 3.18 |
| continuation | 1000 | **+0.59%** | **0.82%** | **1.74%** | 6 / 36 | **4.90** |

- "Below validated" counts values more than 0.05% below the validated LIM. Such values are not valid upper bounds (§7).
- These continuation runs used the flawed phase I (§9). A re-run with the fixed `run_ferro_baseline.m` is pending.

**Baseline target for Phase 3–4:** about 0.8% mean / 1.7% max |error| across the window costs DynIn + continuation **≈ 4.9 s per parameter point** (single core, MATLAB Online, hardware unknown).

## 3. Continuation vs classical
- **Fixed points (Lorenz, ferro):** no time saving. There is a modest accuracy gain at equal iterations: 1000 iterations give 0.89% vs 1.26% mean, and 1.97% vs 3.98% max.
- **Phase-I bound:** a valid upper bound only when the test trajectory is decidedly non-converging. Our first implementation also used undecided trajectories, which is a flaw, fixed in §9.
- **Phase-II extrapolation:** noisy. A cubic through noisy LIM estimates gives wild predictions (e.g. 3.84 when the truth is 2.89). This is our reading of the paper's "4-point C² spline" (see `matlab/README.md`).
- **Forced Duffing:** the paper's showcase. Continuation helps there (§6, §8).

## 4. ~~The reference is loose near Hopf~~ (superseded by §7, §9)
- The original reading was this: DynIn found 1.2162 at r = 8.9 and 2.0157 at Lorenz r = 24.5, below the ray references, so the references must be loose near Hopf.
- **This is wrong.** Re-integrating DynIn's critical points shows that those trajectories actually converge, so the values are invalid (§7, §9).
- Dense, refined ray searches converge to the references: 1.2447 at r = 8.9 and 2.0256 at Lorenz r = 24.5.
- Every DynIn point that genuinely escapes lies above them.

## 5. Still open in Phase 2
- [x] Forced-Duffing continuation: done and graded (§6, §8, §9). Duffing is closed as a baseline check (scope decision in PLAN.md).
- [x] Lorenz reference sweep (`data/phase2/reference_lorenz.csv`).
- [ ] Re-run the ferro continuation baseline with the fixed phase I (`matlab/run_ferro_baseline.m`).
- [ ] Known-hardware timings (desktop MATLAB) for the published table.

## 6. Forced Duffing (ζ = 0.05, ω = 1.1), first grading (2026-10-02)
DynIn full run: 2 seeds × {classical, continuation} × {20, 100} iterations, INR F = 0.008–0.168, IR F = 0.064–0.124. Reference available for F ≤ 0.084 so far (20 INR, 6 IR points).

Signed error vs Python reference (median / worst), time per point:

| branch | mode | 20 it | 100 it | s/point (20 / 100) |
|---|---|---|---|---|
| INR | classical | +11.8% / +145% | +2.9% / +36% | 1.3 / 13.7 |
| INR | continuation | +7.6% / +57% | +2.4% / +16% | 1.2 / 13.5 |
| IR | classical | +104% / +303% | +45% / +153% | 1.2 / 12.0 |
| IR | continuation | +33% / +79% | +30% / +124% | 1.0 / 11.8 |

- Continuation clearly helps on the periodic-orbit problem (unlike fixed points): it cuts the worst-case error by 2–3× at equal cost. This is the qualitative Szabó–Habib claim, reproduced.
- The IR basin is thin (LIM ≈ 0.03–0.04); DynIn at 100 iterations is still 30–45% high there.
- **Spurious near-zero LIMs from continuation:** 4 runs gave values like 0.0014 (INR F = 0.128), 0.0056, 0.009, 0.0012 (IR F = 0.112) mid-branch. These are not upper bounds; a converging trajectory was classified as non-converging. **Resolved (§9):** three of them (0.0090, 0.0014, 0.0012) came from our phase-I flaw. 0.0056 (INR F = 0.148, seed 2) was not in the re-check set; by the same §9 pattern it is presumed invalid.
- IR F = 0.064: DynIn 0.0258 is 16% *below* the reference 0.0306 in all 4 seed-1 runs **Resolved (§9):** DynIn's critical point converges, so the value is invalid and the reference holds.

## 7. DynIn's lowest ferro values are not valid bounds (2026-10-02)
`matlab/run_ferro_critpoints.m` saved DynIn's critical points (`data/phase2/dynin_critpoints.csv`, 27 runs). These are actual trajectory samples: DynIn stores trajectory points in `OutH.vd`, and the critical point is the one closest to the equilibrium. Each was re-integrated in Python (RK4, dt = 0.001 and 0.002, t = 20 000).
- **11 of 27 critical points converge to C+.** The trajectories DynIn counted as non-converging actually converge, so those LIM values are invalid.
- **Mechanism, from the DynIn source (`simulation_DI.m`, lines 76–90):**
  - A trajectory is labelled "converging" as soon as it enters a cell already visited by a converging trajectory. It is labelled "diverging" (type 2) as soon as it enters a cell visited by a diverging one.
  - Cells (0.029 wide here) that straddle the basin boundary contain both kinds, so labels leak across the boundary in both directions.
  - Leaks towards "diverging" put converging trajectories into `vd` and pull the LIM below its true value. The leaked points then label further cells, so errors can chain.
  - More iterations do not cure this. Finer cells only shrink it.
- **Probing ±1 cell (3 000 starts) around each r = 8.9 critical point:**
  - Around the 1.2162 and 1.2225 points, nothing escapes.
  - Around the 1.2356 and 1.2414 points, genuinely escaping starts exist, but the closest is at 1.2448–1.2506. That agrees with the ray/GPU value of 1.2447.
- **Consequence:**
  - "Best-known = min over all methods" is unsafe. DynIn values count only after their critical point is verified.
  - The 2.35% "GPU error" at r = 8.9 was an error in the target.
  - Validated targets are in `data/phase3/ferro_validated.csv`: FP64, 1024 directions + refinement.
  - The same check for Lorenz and Duffing: `matlab/run_critpoints.m`.

## 8. Forced Duffing, full range (reference finished 2026-10-02)
All 456 DynIn rows graded. Signed error, median / worst over / worst under:

| branch | mode | 20 it | 100 it |
|---|---|---|---|
| INR | classical | +8.8 / +340 / −29% | +3.5 / +59 / −18% |
| INR | continuation | +5.4 / +57 / −90% | +3.1 / +49 / −99% |
| IR | classical | +127 / +502 / −13% | +52 / +228 / −33% |
| IR | continuation | +38 / +200 / −94% | +34 / +152 / −24% |

- 23 runs are more than 5% *below* the reference. They are concentrated near the INR fold (F ≥ 0.156) and on IR.
- Resolved in §9: every one of them is invalid, either a DynIn misclassification or a flaw in our phase I. The reference holds.

## 9. Validity check for Lorenz and Duffing (2026-10-02)
`matlab/run_critpoints.m` → `data/phase2/crit_{lorenz,duffing}.csv`, checked with `scripts/verify_critpoints.py`.
- The runs reproduce the earlier `run_duffing.m` values exactly (same seeds), e.g. 0.0090 at INR F = 0.156 and 0.0012 at IR F = 0.112.
- Verdicts are in `*_verified.csv` (`valid` = 1 escapes, 0 converges, −1 not from DynIn's point).

**Lorenz, 32 DynIn values:**
- 11 critical points converge.
- All 6 values below the 300-ray reference are invalid. Every valid value lies above it.
- Same pattern as ferro (§7).

**Duffing, 128 values:**
- *Duffing check method:* re-integrated for 3 000 periods. The orbit's Floquet multipliers are a complex pair, |μ| = e^(−ζT) = 0.75, so a converging start ends within 1e-6. Non-converging starts end O(0.1–2) away, with nothing in between.
- **106 values come from DynIn's critical point; 44 of those points converge**, so those values are invalid. All 10 values more than 1% below the reference are among them. No genuinely escaping point lies more than 1% below the reference, so the ray reference holds.
- **22 values come from our phase-I bound.** DynIn found nothing closer, and its point stayed at the orbit point. Three of them are the near-zero values (0.0090, 0.0014, 0.0012).
- **Cause, a flaw in our implementation, now fixed.**
  - Phase I starts on the previous critical point, i.e. right on the basin boundary. The trajectory lingers near the saddle for a long transient.
  - It is still settling at tfinal = 300, so it was counted as non-converging. Its closest approach was then taken as the bound, and that is the converging tail, so the bound is nearly zero.
  - Reproduced in Python for IR F = 0.112: the trajectory leaves the boundary at t ≈ 262 and is 1e-3 from the orbit at t = 300.
- **Rule (all codes):** the closest approach of an *undecided* trajectory is never used as a bound. Only decided escapes give one.
  - Fixed in `matlab/duffing/classify_periodic.m`: it extends the horizon in blocks until the trajectory is decided, and otherwise uses the start distance only.
  - Fixed in `matlab/continuation/classify_trajectory.m` and in the embedded copies in all `run_*.m` scripts.
  - Fixed in `ferro/gpu_lim.py` and `ferro/lim_reference.py`. All existing references had 0 undecided rays, so no reference value changes.
- **Consequence:** the Phase 2 Duffing and ferro continuation baselines were produced with the flawed phase I. They are to be re-run with the fixed scripts on known hardware in Phase 4. The DynIn-classical numbers are unaffected.

## 10. Ferro baseline re-run with the fixed phase I (2026-10-03)
`data/phase2/dynin_ferro_baseline_v2.csv`, verified in `..._v2_verified.csv`: every critical point was re-integrated at dt = 0.002 and 0.001, t = 20 000, with no shortcut.
- **LIM values are identical to the first run** (same seeds). In ferro, phase I never met an undecided trajectory, so the §9 fix changes nothing here.
- Timing: 5.10 s/point for continuation at 1000 iterations (4.9 before; MATLAB Online variance).
- **Invalid values (the critical point converges to C+):**

| mode | 100 it. | 300 it. | 1000 it. |
|---|---|---|---|
| classical | 4/36 | 8/36 | 13/36 |
| continuation | 5/36 | 10/36 | 18/36 |

  - Invalid values grow with iterations: more trajectories mean more cell contamination.
  - All 19 values more than 0.05% below the certified LIM are invalid.
  - Every valid DynIn value lies at least 0.10% above the certified LIM.
- Figure: `figures/phase3_ferro_dynin_vs_gpu.png`.

## 10. Grading "their way" (Szabó & Habib Table 3), preview on the old runs (2026-10-29)
- **Paper-style grid reference** (`scripts/duffing_grid_reference.py`, `data/phase2/duffing_grid_reference.csv`):
  - Setup: 100 × 100 starts per time section, 30 sections, window ±2.5 × the ray LIM.
  - Result: median +3.6% above the ray reference (range −1.5% to +3.8%). This is the grid-spacing bias.
  - Our references also agree by eye with their Fig. 7b: INR 0.45 → 0.03, IR about 0.01–0.04.
- **The reference does not explain the gap.** On the old runs (2 seeds, 20 and 100 iterations), Table-3 statistics give these mean |errors|:

  | | grid ref | ray ref | paper |
  |---|---|---|---|
  | INR, continuation, 100 it | 9.3% | 10.0% | 0.69% |
  | INR, classical, 100 it | 7.5% | 8.8% | 0.71% |
  | IR, continuation, 100 it | 43% | 46% | 1.03% |
  | IR, classical, 100 it | 60% | 64% | 1.56% |

  Classical DynIn does not use our continuation code, and it is also 10–40× off the paper.
- **DynIn's error scales with the LIM measured in DynIn cells** (cell = 10/701 = 0.0143, as in their Table 2). Mean |error| at 100 iterations, by LIM in cells:

  | LIM in cells | classical | continuation |
  |---|---|---|
  | ≤ 2 | 79% | 62% |
  | 2–5 | 44% | 30% |
  | 5–10 | 14% | 27% |
  | 10–20 | 9% | 11% |
  | 20–40 | 7% | 3.5% |

  The IR LIM is only 1–3 cells wide, so DynIn cannot resolve it with these settings.
- **Open:** how the paper gets 1% on IR with the same cell size. One possibility: their reference also uses DynIn's cell classification ("if a trajectory reaches an already classified cell, the simulation is interrupted", Sec. 2.2), so it would share DynIn's cell bias and not be independent. Not proven.
- **Next:**
  - `matlab/run_duffing_v2.m`: fixed phase I, 20/40/100 iterations, critical points saved.
  - Grade with `scripts/grade_duffing_paperstyle.py --verify`.
  - Optional test of the cell hypothesis: IR at 100 iterations with discr = 2801.
- **Seed 1 of the v2 re-run** (fixed phase I; MATLAB Online, Xeon Platinum 8488C; transcribed from the console log into `data/phase2/dynin_duffing_v2_seed1_from_log.csv`, all 12 sweep means checked against MATLAB's summary). Mean |error| vs the grid reference at 20/40/100 iterations:

  | | ours | paper |
  |---|---|---|
  | INR, continuation | 8.6 / 6.7 / 6.4% | 1.6 / 1.0 / 0.7% |
  | INR, classical | 28 / 11 / 7.0% | 232 / 130 / 0.7% |
  | IR, continuation | 40 / 49 / 51% | 11 / 4.7 / 1.0% |
  | IR, classical | 120 / 72 / 47% | 181 / 124 / 1.6% |

  - Timings reproduce: 0.9–1.3 / 2.3–2.9 / 11.5–12.7 s per set.
  - Paused here by the user (2026-10-29). Still to do: the validity check of the critical points (needs the CSV from MATLAB Drive) and more seeds.
