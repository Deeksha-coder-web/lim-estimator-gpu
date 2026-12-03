"""Paper A audit: recompute every number quoted in the paper from the raw data files.
No new integrations; reads data/phase3, the datasheet, the laptop logs, data/paper and the Stage 4 data.
Prints one line per claim: label | value | source. Output: data/paper/claims_recomputed.csv.
    .venv/bin/python scripts/paper_recompute_claims.py"""
import glob, math, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from ferro.model import Params, convective_point, eigenvalues, hopf_r

DS = "data/m1_20_datasheet"
TM = "data/eps_plus/rtx5050_i7_2026-10-29"
S4 = "data/eps_plus/parameter_plane_2026-11-23"
rows = []


def claim(label, value, source):
    rows.append(dict(claim=label, value=value, source=source))
    print(f"{label:70s} | {value} | {source}")


def logs(pattern):
    out = []
    for f in sorted(glob.glob(f"{TM}/logs/{pattern}")):
        for run, nd, prec, tot in re.findall(r"^(\S+)\s+(\d+) dirs (\w+):\s+([\d.]+) s total", open(f).read(), re.M):
            out.append((run, int(nd), prec, float(tot)))
    return pd.DataFrame(out, columns=["run", "dirs", "prec", "total"])


val = pd.read_csv("data/phase3/ferro_validated.csv"); L = val.LIM_validated.values
p0 = Params(); rH = hopf_r(p0)[0]
claim("Hopf point r_H (M1=20, M3=1.1)", f"{rH:.4f}", "ferro/model.py")
claim("window r/r_H", f"{7.8 / rH:.3f}-{8.9 / rH:.3f}", "")
for r in (8.9,):
    p = p0.with_(r=r); d = abs(np.max(eigenvalues(convective_point(p), p).real))
    claim(f"decay |Re lambda| and horizon at r={r}", f"{d:.4f}, {4 * math.log(100) / d:.0f}", "eigenvalues")
c = pd.read_csv("data/phase3/ferro_boundary_certificate.csv")
dev = 100 * np.maximum(abs(c.LIM_validated / c["cert_dt5e-4"] - 1), abs(c.LIM_validated / c["cert_dt1e-3"] - 1))
claim("boundary-pair certificate vs reference, max |diff|", f"{dev.max():.5f} %", "data/phase3/ferro_boundary_certificate.csv")
a = open("data/phase3/audit_ferro.log").read()
claim("ball check: random interior starts not settling (12 points x 1000)", str(sum(int(x) for x in re.findall(r"\|\s+(\d+)\s+\|\s+\d+\s+(?:CHECK|OK)", a))), "data/phase3/audit_ferro.log")
at = pd.read_csv("data/phase3/ferro_attractor_certificate.csv")
claim("attractor closest approach to C+, min over r", f"{at.d_attr.min():.3f} (LIM max {at.LIM_validated.max():.3f})", "ferro_attractor_certificate.csv")
u = pd.read_csv("data/phase3/ferro_upo_certificate.csv"); ratio = u.LIM_validated / u.d_UPO
claim("LIM / distance to UPO", f"{ratio.min():.3f}-{ratio.max():.3f}", "ferro_upo_certificate.csv")
h = open("data/phase3/horizon_test.log").read()
claim("horizon test: rays changed for t_min 250..2500", ", ".join(re.findall(r"rays changed: esc (\d+)", h)[:4]), "horizon_test.log")
claim("horizon test: max LIM change when 4 ln100/decay is halved", re.findall(r"max LIM change ([\d.e+-]+)%", h)[4] + " %", "horizon_test.log")

# accuracy
g = pd.read_csv(f"{DS}/1_gpu/gpu_timings_T4_eps+1_M1_20.csv"); m4 = pd.read_csv(f"{DS}/3_cpu_dynin_baseline/cpu_timings_M4_eps+1_M1_20.csv", comment="#")
rg = pd.read_csv(f"{TM}/results_gpu_LAPTOP-129TE06C.csv", comment="#"); ri = pd.read_csv(f"{TM}/results_cpu_LAPTOP-129TE06C.csv", comment="#")
ref = lambda d: d[(d.run.isin(["refined", "dense+ref"])) & (d.n_dirs == 256)].max_abs_err_pct
claim("refined worst error, T4 / M4 / RTX / i7", " / ".join(f"{ref(d).max():.5f}" for d in (g, m4, rg, ri)) + " %", "timing CSVs")
glob_ = lambda d: d[(d.run == "global") & (d.n_dirs == 256) & (d.precision == "float32")]
claim("global 256 FP32 mean / worst, T4 / M4 / RTX / i7",
      " ; ".join(f"{glob_(d).mean_err_pct.iloc[0]:.4f}/{glob_(d).max_abs_err_pct.iloc[0]:.4f}" for d in (g, m4, rg, ri)) + " %", "timing CSVs")
dn = np.load("data/phase3/lim_dense_refined_d.npy"); gi = [int(np.argmin(abs(dn[:, 0] - r))) for r in val.r]
e = 100 * np.abs(dn[gi, 1] / L - 1); claim("T4 sweep+refinement curve at the 12 r: mean / worst", f"{e.mean():.5f} / {e.max():.5f} %", "lim_dense_refined_d.npy")
cp = pd.read_csv("data/eps_plus/cpu_values_M4.csv"); e = 100 * np.abs(cp.LIM_cpu_refined / cp.LIM_certified - 1)
claim("M4 CPU refined (recomputed) mean / worst", f"{e.mean():.5f} / {e.max():.5f} %", "cpu_values_M4.csv")

# DynIn
d = pd.read_csv(f"{DS}/3_cpu_dynin_baseline/dynin_values_timings_eps+1_M1_20.csv")
for (cont, it), x in d.groupby(["continuation", "n_iter"]):
    claim(f"DynIn {'cont' if cont else 'class'} {it} it: mean/worst |err|, s/value, invalid",
          f"{x.err.abs().mean():.3f}/{x.err.abs().max():.3f} %, {x.time_s.mean():.2f} s, {(x.verdict != 'valid').sum()}/{len(x)}", "dynin datasheet")
claim("DynIn invalid total", f"{(d.verdict != 'valid').sum()} of {len(d)}", "")
di = pd.read_csv(f"{TM}/dynin_ferro_baseline_i7.csv"); mm = d.merge(di, on=["continuation", "n_iter", "seed", "r"], suffixes=("", "_i7"))
claim("DynIn i7 re-run: max |LIM diff| vs MATLAB Online", f"{np.abs(mm.LIM - mm.LIM_i7).max():.2e}", "dynin_ferro_baseline_i7.csv")
x = di[(di.continuation == 1) & (di.n_iter == 1000)]
claim("DynIn cont 1000 on i7: 12-value total (mean over seeds), s/value", f"{x.time_s.sum() / 3:.2f} s, {x.time_s.mean():.2f}", "")

# laptop timings (median of runs)
lg, lc = logs("her_gpu_run*.txt"), logs("her_cpu_t20_run*.txt")
for name, dd in (("RTX 5050", lg), ("i7 20 thr", lc)):
    for run in ("global", "refined", "dense", "dense+ref"):
        s = dd[(dd.run == run) & (dd.dirs == 256) & (dd.prec == "float32")].total
        if len(s):
            claim(f"{name} {run} 256 FP32: median total (runs)", f"{s.median():.2f} s ({', '.join(f'{v:.2f}' for v in s)})", "laptop logs")
claim("T4 global/refined/dense/dense+ref totals (single runs)", ", ".join(f"{v:.2f}" for v in g[g.n_dirs == 256][g.precision == 'float32'].total_s), "T4 CSV (1 run each)")
claim("M4 global/refined/dense totals (single runs)", ", ".join(f"{v:.2f}" for v in m4[(m4.n_dirs == 256) & (m4.precision == 'float32')].total_s), "M4 CSV (1 run each)")
sg = pd.read_csv(f"{TM}/scaling_gpu_LAPTOP-129TE06C.csv", comment="#"); sc = pd.read_csv(f"{TM}/scaling_cpu_LAPTOP-129TE06C.csv", comment="#")
claim("RTX batched s/value (n=1,4,16,64,256; median of 3)", ", ".join(f"{v:.4f}" for v in sg.s_per_point), "scaling_gpu CSV")
claim("i7 batched s/value (n=1,4,16,64; 1 run)", ", ".join(f"{v:.3f}" for v in sc.s_per_point), "scaling_cpu CSV")

# Stage 4
m = pd.read_csv(f"{S4}/stage4_map.csv"); v = pd.read_csv(f"{S4}/stage4_map_validation.csv")
ok = v[v.error_percent.abs() < 1]
claim("Stage 4 validation: within 1 % / worst of those / mean", f"{len(ok)} of {len(v)} / {ok.error_percent.abs().max():.4f} % / {ok.error_percent.abs().mean():.4f} %", "stage4_map_validation.csv")
gg = m[m.M1 >= 8].groupby(m.r_over_rH.round(4)).LIM_over_xe; sp = (gg.max() - gg.min()) / gg.mean() * 100
claim("Stage 4 spread of LIM/|C+| over M1>=8", f"{sp.min():.2f}-{sp.max():.2f} %", "stage4_map.csv")
n = pd.concat([pd.read_csv(f"{S4}/nearhopf.csv"), pd.read_csv(f"{S4}/nearhopf2.csv")])
for M1 in (20.0, 50.0):
    q = n[n.M1 == M1].sort_values("r"); xx, yy = np.log(q.rH - q.r), np.log(q.LIM)
    cc = math.exp(np.mean(yy - 0.5 * xx)); ex = np.polyfit(xx, yy, 1)[0]; loc = np.diff(yy.values) / np.diff(xx.values)
    claim(f"near-Hopf M1={M1:g}: c in c*sqrt(rH-r), free exponent, local exponents", f"{cc:.3f}, {ex:.3f}, {loc.min():.3f}-{loc.max():.3f} ({len(q)} points)", "nearhopf*.csv")
loc = math.log(L[-2] / L[-1]) / math.log((rH - 8.8) / (rH - 8.9))
claim("local exponent from OUR certified r=8.8, 8.9", f"{loc:.3f}", "ferro_validated.csv")
claim("sqrt law 3.83*sqrt(rH-8.9) vs certified 8.9", f"{3.83 * math.sqrt(rH - 8.9):.4f} vs {L[-1]:.4f}", "")

# data/paper results
ma = pd.read_csv("data/paper/matched_accuracy.csv"); claim("matched accuracy (1 thread, M4, 1 run)", "; ".join(f"N={int(r.n_dirs)}: {r.s_per_value:.2f}s {r.mean_abs_err_pct:.3f}/{r.max_abs_err_pct:.3f}%" for r in ma.itertuples()), "matched_accuracy.csv")
cv = pd.read_csv("data/paper/checks_convergence.csv"); claim("convergence max |change| per variant", "; ".join(f"{k}: {g_.change_vs_production_pct.abs().max():.5f}%" for k, g_ in cv.groupby("variant", sort=False)), "checks_convergence.csv")
pr = pd.read_csv("data/paper/checks_precision.csv"); claim("FP32 vs FP64 rays agree 1e-4 / 1e-3; max LIM diff", f"{pr.rays_agree_1e4.sum()}/{pr.rays.sum()}, {pr.rays_agree_1e3.sum()}/{pr.rays.sum()}; {pr.LIM_diff_pct.abs().max():.5f} %", "checks_precision.csv")
mc = pd.read_csv("data/paper/checks_multicrossing.csv"); claim("re-entering rays; skipped by step 0.1", f"{mc.rays_reentering.sum()} of {mc.rays.sum()}; {mc.rays_missed_by_step_0p1.sum()}", "checks_multicrossing.csv")
bs = pd.read_csv("data/paper/basin_stability.csv"); claim("BS(C+) r=7.8 -> 8.9; LIM ratio", f"{bs.BS_Cplus.iloc[0]:.4f} -> {bs.BS_Cplus.iloc[-1]:.4f} (x{bs.BS_Cplus.iloc[0] / bs.BS_Cplus.iloc[-1]:.1f}); LIM x{L[0] / L[-1]:.2f}", "basin_stability.csv")
ns = pd.read_csv("data/paper/norm_sensitivity.csv"); claim("norm: ratio LIM(8.9)/LIM(7.8) euclid/equil/attract", " / ".join(f"{ns[f'{k}_rel'].iloc[-1]:.4f}" for k in ("euclid", "equil", "attract")), "norm_sensitivity.csv")
pd.DataFrame(rows).to_csv("data/paper/claims_recomputed.csv", index=False)
