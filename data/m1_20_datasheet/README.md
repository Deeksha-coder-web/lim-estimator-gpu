# Our LIM results: package for comparison (prepared 2026-10-21)

LIM of the steady convective state C+ in the generalized Lorenz model of ferroconvection (Laroze et al. 2013):

    A' = σ(B − A) + ε Q B C,   B' = rA − B − AC,   C' = AB − bC,   Q = σ m/(π r)

- σ = Pr = 10, b = 8/3 (k = π/√2), m = π k² M1 M3 / (π² + k²(1+M1)M3), M3 = 1.1, V = 0.
- r = Ra/Ra_s, so r = 1 is the onset.
- ε = +1 is the published sign (Laroze 2013 eq. 16).
- ε = −1 is the re-derived sign (curl of the Kelvin force). It is still to be confirmed with the mentor, so both are given.

**LIM** = the radius of the largest ball, in the variables (A, B, C) with the plain Euclidean norm, around C+ = (+A*, +B*, C*) whose every point converges to C+.

| folder | contents |
|---|---|
| `1_gpu/` | GPU used: Google Colab NVIDIA Tesla T4, 15360 MiB, driver 580.82.07; numba 0.61.2, numpy 2.1.3, python 3.13.15 (`nvidia-smi.txt`). Also the GPU timings |
| `2_gpu_lim_code/` | the estimator (`ferro/gpu_lim.py`: one source compiled for CPU with Numba and for GPU with Numba-CUDA), scale-aware settings (`ferro/scaled.py`), model (`ferro/model.py`), the Colab notebook + code bundle, and the scripts that produced and certified the values. **All settings: `SETTINGS.md`** |
| `3_cpu_dynin_baseline/` | CPU timings (same code on an Apple M4), DynIn + Szabó–Habib continuation baseline (MATLAB script, values, per-point times, and a validity verdict for every DynIn value) |
| `4_lim_values/` | **LIM values at full precision for r/r_H = 0.90, 0.95, 0.975, 0.99, 0.995, M1 = 5, both signs**, plus the full 20-point tables |

## Important: which numbers belong to which case
- **The five-point values (folder 4)** are for **M1 = 5**, both signs. They were computed on the **CPU, in FP64** (256 directions), then certified. **No GPU or DynIn runs exist for M1 = 5.**
- **The GPU, CPU and DynIn timings (folders 1 and 3)** are for the **ε = +1, M1 = 20** reference window, r = 7.8 … 8.9 (12 points) and a 111-point sweep.
- So a timing comparison has to use the M1 = 20 case. A value comparison can use M1 = 5.

## Five-point values (full table in `4_lim_values/LIM_five_points_M1_5_both_signs.csv`)
- `LIM_256dirs_FP64`: the estimator output.
- `LIM_certified_upper_bound`: the final value. It is a rigorous upper bound, and the true LIM lies within the stated % below it.

## Code versions
- `2_gpu_lim_code/ferro/` is the **current** code. The M1 = 5 values were computed with it.
- `2_gpu_lim_code/notebook/ferro_gpu.zip` is the bundle the **T4 timings** were run with (2026-10-03). It predates one later rule: the undecided-tail check for closest approaches. That rule leaves the ε = +1, M1 = 20 values unchanged (checked), so the timings stand.
