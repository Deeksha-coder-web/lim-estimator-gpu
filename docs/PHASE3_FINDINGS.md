# Phase 3 findings — brute-force LIM estimator (2026-10-02)

> **Sign:** all results in this file are for **ε = +1**, M1 = 20 (plus Lorenz). For ε = −1 the same estimator, with scale-aware settings (`ferro/scaled.py`), was used for a certified comparison at M1 = 5: `EPS_MINUS_FINDINGS.md` §4–5. No GPU runs for ε = −1.

Code: `ferro/gpu_lim.py`. One scalar numerical core compiled for both CPU (Numba, `prange`) and GPU (Numba CUDA).
- `estimate`: march + bisection along rays from the equilibrium, plus the closest approach of escaping trajectories.
- `estimate_refined`: adds local cone refinement around the best directions.
- Tests (`tests/test_gpu_lim.py`): CPU = Python reference; CUDA-simulator build bit-identical to CPU, including refinement.

## Validated ferro targets (`data/phase3/ferro_validated.csv`)
- Settings: FP64, 1024 Fibonacci directions + 3 refinement rounds (8 best × 32), on CPU (Mac M4, 296 s).
- Refinement changes the LIM only in the 4th decimal: 0.01–0.04% below the 1024-direction global pass.
- Zero undecided rays.
- These replace the "min over all methods" targets: several DynIn values are invalid (PHASE2_FINDINGS §7).

## Timing, ferro window r = 7.8–8.9 (12 points), 256 directions, global pass

| hardware | precision | s / point | note |
|---|---|---|---|
| Colab T4 GPU | FP32 | **0.50** | 1024 dirs: 0.54; 4096 dirs: 1.02 |
| Colab T4 GPU | FP64 | 6.98 | T4 has weak FP64 |
| Apple M4, 10 cores (4P + 6E) | FP32 | 3.18 (provisional) | `data/phase3/cpu_ferro_timing.csv`; power state not recorded |
| Apple M4, 10 cores | FP64 | 3.60 | |
| DynIn + continuation, MATLAB Online, 1 core | FP64 | 4.9 | ~0.9% mean / 2% max error, and can report invalid values |

- FP32 and FP64 agree to within 0.01% on every point.
- Error of the 256-direction global pass against the validated targets: mean −0.015% (it is the same algorithm at fewer rays).
- The GPU is under-filled at 12 × 256 rays: time is set by the slowest trajectory, not by the work. The dense sweep in `archive_eps_plus/colab/phase3b_gpu_ferro.ipynb` measures throughput when the GPU is full.

## Dense sweep on the T4 (phase3b notebook, `data/phase3/lim_dense_refined.npy`)
- Run: FP32, 256 directions + 3 refinement rounds, r = 7.80–8.90 in steps of 0.01 (111 points).
- Agreement with the FP64 validated targets at the 12 graded points: mean −0.0003%, worst 0.0011%.
- The curve is smooth and monotone.
- Figure `figures/phase3_ferro_gpu_vs_dynin.png`, right panel: every DynIn value that lies below the validated value comes from a critical point that actually converges. Every DynIn point that genuinely escapes lies above. This is consistent with the validated values being the true LIM.
- Timing (`data/phase3/gpu_ferro_t4_v2.csv`, T4, FP32):

| run | points | s / point | max error vs validated |
|---|---|---|---|
| global, 256 dirs | 12 | 0.50 | 0.017% |
| global + refinement | 12 | 1.24 | 0.0016% |
| global, dense sweep | 111 | **0.079** | 0.017% |
| global + refinement, dense sweep | 111 | **0.22** | 0.0009% |
| *DynIn + continuation, 1 core* | 12 | *4.9* | *~2% (and invalid values possible)* |
| *same code, Mac M4 10 cores* | 12 | *3.2* | 0.014% |

- On a filled GPU, the refined estimate costs 0.22 s per point: about 22× faster than DynIn and about 14× faster than the same code on the M4.
- Caveat 1: "error vs validated" measures convergence of our own method (the targets are the same algorithm in FP64 with more rays). The independent evidence is the DynIn critical-point check.
- Caveat 2: DynIn at a dense spacing was not timed. Continuation with smaller steps might need fewer iterations per point. To measure in Phase 4.
- FP32 leaves a few undecided trajectories (673 over the whole dense+refined run); FP64 leaves none. They are counted as escaping (conservative), and the results agree with FP64 to 0.001%, so the effect is negligible. To report.

## Timing hygiene (2026-10-02)
- A re-run on battery with macOS Low Power Mode on took 5.95 s/point (FP32, 256 dirs, 12 points), against 3.18 s earlier.
- CPU timings must be taken on mains power with Low Power Mode off, and the power state recorded. The M4 numbers are provisional until re-measured.

## Open
- [x] T4 run of `phase3b` notebook.
- [-] Periodic-orbit (Duffing) GPU estimator: dropped (scope decision, PLAN.md).
- [x] Lorenz/Duffing DynIn critical-point check (PHASE2_FINDINGS §9).
- [x] Final T4 run with the corrected classifier (phase3c).
- [x] CPU timings on mains power, Low Power Mode off (see "Production horizon and CPU timings").

## Recheck status (2026-10-02, paused because the laptop overheated) — *superseded by "Recheck completed" below; the Lorenz recompute was skipped (out of scope)*
- **Fixed: escape rule.** "Escaped" now means settled on C− (`esc_mode=1`), no longer "A changed sign". The audit showed that 96 of 2 000 shell starts at r = 7.8 cross A = 0 and still settle on C+.
- **Fixed: closest-approach bounds.** Trajectories still undecided at the horizon (chaotic attractor) give closest-approach bounds only with `close_undecided=True`. This is justified by horizon independence: identical results at 2 500, 10 000, 20 000 and 40 000.
- **Fixed: CPU scheduling.** The CPU kernel now interleaves parameter points across threads. Before, the near-Hopf points all landed on one thread.
- **Ferro validated targets recomputed with the fixed classifier** (`data/phase3/ferro_validated.csv`; old copy `ferro_validated_v1.csv`): identical to v1 to 5 decimals, and identical with a 4x horizon.
- **Not finished:**
  - the Lorenz recompute: `PYTHONPATH=. .venv/bin/python scripts/phase3_validated_v2.py lorenz`
  - the audits: `scripts/audit_targets.py ferro` and `scripts/audit_targets.py lorenz`, about 30 min, on mains power
- **Then still to do:**
  - rebuild the Colab zip
  - final T4 run
  - CPU timings on mains power
  - MATLAB `run_ferro_baseline.m` re-run

## Recheck completed for ferro (2026-10-03)
**Validated targets (`ferro_validated.csv`, corrected classifier) are certified at all 12 points:**

| check | method | result |
|---|---|---|
| Upper bound | Boundary-pair certificate (`scripts/boundary_certificate.py`): bisect a converging / non-converging pair along the best direction to 1e-12 with a shortcut-free RK4 (dt = 5e-4 and 1e-3). The basin boundary lies between them and is invariant, so it passes within max(\|φ(L) − C+\|, \|φ(H) − C+\|) + separation of C+ | equals LIM_validated to ≤ 0.0004% at all 12 r, both step sizes (`ferro_boundary_certificate.csv`) |
| No gaps inside | 1 000 random starts per r inside the ball (half on the 0.999 LIM sphere), shortcut-free, t ≤ 20 000 | all settle on C+, 12/12 points (`audit_ferro.log`) |
| Horizon | best direction at 1x and 4x horizon; whole runs at 2 500 … 40 000 | identical |
| UPO bound | distance from C+ to the subcritical-Hopf UPO (`ferro_upo_certificate.csv`) | 5–6% above the LIM: valid but loose. The boundary (the UPO's stable manifold) comes closer to C+ than the UPO itself |
| Chaotic attractor | closest approach to C+ over 10^5 time units (`ferro_attractor_certificate.csv`) | ≥ 3.40 at all r: the attractor does not set the LIM |

- Old "A changed sign" rule: in the shell 1–3 LIM, up to 21/500 starts at r = 7.8 cross A = 0 and still settle on C+. This falls to 0 for r ≥ 8.7. The old rule did not change any LIM value, but it was unjustified and is gone.
- `scripts/audit_targets.py`, certificate column: replaying the bisection boundary point alone is ill-posed (the point sits on the basin edge, and its fate depends on the integrator). It is superseded by the boundary-pair certificate.

## T4 with the corrected classifier (`data/phase3/gpu_ferro_t4_v3.csv`, notebook phase3c)
- Accuracy is unchanged: the dense curve agrees with the old-classifier curve to 1e-5 %, and with the validated targets to ≤ 0.0009%.
- Cost rose because chaotic trajectories now run to the horizon:

| run | s / point (old shortcut) | s / point (corrected) |
|---|---|---|
| global 256, 12 points, FP32 | 0.50 | 0.78 |
| global 256, 12 points, FP64 | 6.99 | 11.67 |
| dense 111 points, global | 0.079 | 0.23 |
| dense 111 points + refinement | 0.22 | **0.76** |

- Against DynIn + continuation (4.9 s/point, 0.8% mean / 1.7% max): about 6x faster, with ~1000x smaller error and no invalid values.
- Speed-up to test: the horizon (t_min = 2 500) is far longer than needed (results identical from 2 500 to 40 000). Find the shortest horizon with identical results, then re-time.

## Production horizon and CPU timings (2026-10-03, AC power, Low Power Mode off)
- **Horizon** (`data/phase3/horizon_test.log`):
  - t_min = 250 gives identical per-ray results (all 3 072 rays) to t_min = 2 500, at half the CPU time.
  - The decay-scaled term 4 ln100 / |Re λ| must stay: halving it changes the LIM by up to 98% near Hopf (slowly converging starts become "undecided"). This is the same failure as DynIn with a short tfinal.
  - Production setting: t_min = 250, factor 4 ln100.
- **CPU timings** (`data/phase3/cpu_ferro_timing_v2.csv`), Apple M4, 10 cores, production settings:

| run | points | s / point | max error vs validated |
|---|---|---|---|
| global 256, FP32 | 12 | 2.59 | 0.017% |
| global 256, FP64 | 12 | 2.67 | 0.017% |
| global 256 + refinement, FP32 | 12 | 11.06 | 0.0012% |
| global 256, FP32, dense | 111 | 2.76 | 0.017% |

  - The CPU is saturated at 12 points, so per-point cost does not fall with batch size, unlike the GPU.
  - Core-normalised: DynIn ≈ 5 core-s/point (1 core, ~1–2% error); brute-force CPU ≈ 26 core-s/point (0.017% error). Per core, DynIn is cheaper. Brute force buys accuracy and validity.
  - A matched-accuracy comparison (fewer directions to reach ~1–2%) and DynIn parallelised over r are Phase 4 items.
- **T4 with the production horizon** (`data/phase3/gpu_ferro_t4_v4.csv`, notebook phase3d): accuracy is identical to the 2 500 horizon (same errors, same dense curve).

**Phase 3 summary, ferro window, production settings** (s / point):

| run | T4 GPU | M4 CPU, 10 cores | DynIn + continuation, 1 core |
|---|---|---|---|
| 12 points, global 256, FP32 | 0.78 | 2.59 | 4.9 (12 points, 1000 it.) |
| 12 points, + refinement | 2.12 | 11.06 | — |
| 111 points, global 256 | **0.135** | 2.76 | — |
| 111 points, + refinement | **0.36** | ≈ 11 (saturated) | — |
| max error vs validated | 0.017% global / 0.0009% refined | same | 1.74% (+ invalid values) |

- With 12 points the GPU is under-filled: the r = 8.9 point, with horizon 2 615, sets the wall time.
- With 111 points the GPU is about 20x (global) to 30x (refined) faster than the 10-core CPU. It is about 36x (global) / 14x (refined) faster than DynIn per point, at 100–1000x smaller error.

## Caveat on the production horizon (2026-10-03)
- t_min = 250 was shown to be identical to 2 500 for the ε = +1 window r = 7.8–8.9, which lies entirely *inside* the coexistence window.
- **Outside a coexistence window, chaotic transients eventually settle, and t_min = 250 underestimates the LIM** (found for ε = −1, EPS_MINUS_FINDINGS §4). Use ≥ 2 500 there and check with a 4x horizon.
- The ε = +1 GPU/CPU results above are unaffected.
- Since 2026-10-03, `ferro/gpu_lim.py` also takes the closest approach of an undecided trajectory only if it ends farther than half its start radius from C+. The ε = +1 values are unchanged (checked).
