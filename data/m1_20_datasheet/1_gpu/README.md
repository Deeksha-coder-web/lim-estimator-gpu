# GPU
- GPU: **NVIDIA Tesla T4** (free Google Colab runtime "T4 GPU").
- `nvidia-smi.txt`: Tesla T4, 15360 MiB, driver 580.82.07; numba 0.61.2, numpy 2.1.3, python 3.13.15 (captured 2026-10-21 on a fresh session).
- The older instructions below are kept for reference. To capture them, open `../2_gpu_lim_code/notebook/phase3d_gpu_ferro.ipynb` in Colab (Runtime → T4 GPU) and run only the first cell, which prints

      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
      numba / numpy / python versions

  Then paste the output into `nvidia-smi.txt` in this folder. Optionally also run a plain `!nvidia-smi` cell for the full output.
- Timings: `gpu_timings_T4_eps+1_M1_20.csv` (production settings, notebook phase3d).
