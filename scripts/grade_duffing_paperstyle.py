"""Grade the forced-Duffing DynIn runs the way Szabo & Habib (2026) do in Table 3, next to their numbers.

Their statistic: for each orbit (INR, IR), mode (continuation / classical) and iteration count, the mean
LIM error (%) over the examined forcing-amplitude interval and the mean computational time per
parameter set, averaged over 10 repeats. Their reference: whole-basin identification on a 100 x 100
grid of initial conditions in each of 30 time sections.

We grade against two references:
  grid : the paper-style reference (scripts/duffing_grid_reference.py; window and grid spacing are our
         choice, the paper does not state them)
  ray  : our ray-march + bisection reference (scripts/phase2_duffing_reference.py), 48 directions per section
Error = |LIM_DynIn / LIM_ref - 1| (the paper does not say whether it averages signed or absolute errors;
we report mean |error| and also the median signed error). With --verify, every DynIn critical point is
re-integrated (scripts/verify_critpoints.py) and the statistics are also given for valid values only.

    .venv/bin/python scripts/grade_duffing_paperstyle.py [dynin_csv] [--verify]
Default input: data/phase2/dynin_duffing_v2.csv (from matlab/run_duffing_v2.m).
Writes <input>_graded.csv (per run) and <input>_table3.csv (summary)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts")

PAPER = pd.DataFrame([  # Table 3 of Szabo & Habib (2026): LIM error (%), time (s) per parameter set
    ("INR", 1, 20, 1.63, 1.515), ("INR", 0, 20, 232.45, 2.634), ("INR", 1, 40, 1.03, 3.496), ("INR", 0, 40, 130.26, 5.392),
    ("INR", 1, 100, 0.69, 15.308), ("INR", 0, 100, 0.71, 16.687),
    ("IR", 1, 20, 11.13, 1.002), ("IR", 0, 20, 181.13, 2.498), ("IR", 1, 40, 4.72, 2.539), ("IR", 0, 40, 124.25, 4.932),
    ("IR", 1, 100, 1.03, 13.506), ("IR", 0, 100, 1.56, 15.481)],
    columns=["orbit", "continuation", "n_iter", "paper_err_pct", "paper_time_s"])


def main(path, verify):
    d = pd.read_csv(path)
    d["F"] = d.F.round(4)
    ray = pd.read_csv("data/phase2/duffing_reference.csv"); ray.columns = ["F", "branch", "LIM_ray", "x0", "v0"]
    ray["F"] = ray.F.round(4)
    grid = pd.read_csv("data/phase2/duffing_grid_reference.csv")[["F", "branch", "LIM_grid"]]; grid["F"] = grid.F.round(4)
    d = d.merge(ray[["F", "branch", "LIM_ray"]], on=["F", "branch"]).merge(grid, on=["F", "branch"], how="left")
    for k in ("ray", "grid"):
        d[f"err_{k}"] = 100 * (d.LIM / d[f"LIM_{k}"] - 1)
    d["orbit"] = np.where(d.branch == 0, "INR", "IR")
    if verify:
        from verify_critpoints import check_duffing
        cache = path.replace(".csv", "_verified.csv")
        if os.path.exists(cache):
            d = d.merge(pd.read_csv(cache)[["branch", "continuation", "n_iter", "seed", "F", "valid"]].assign(F=lambda x: x.F.round(4)),
                        on=["branch", "continuation", "n_iter", "seed", "F"])
        else:
            d["valid"] = check_duffing(d)
            d.to_csv(cache, index=False)
    d.to_csv(path.replace(".csv", "_graded.csv"), index=False)

    def stats(x):
        out = dict(seeds=x.seed.nunique(), n=len(x), time_s=x.time_s.mean())
        for k in ("grid", "ray"):
            out[f"err_{k}"] = x[f"err_{k}"].abs().mean()
            out[f"median_signed_{k}"] = x[f"err_{k}"].median()
        if "valid" in x:
            v = x[x.valid == 1]
            out["invalid"] = int((x.valid == 0).sum())
            out["err_grid_valid"] = v.err_grid.abs().mean(); out["err_ray_valid"] = v.err_ray.abs().mean()
        return pd.Series(out)
    t = d.groupby(["orbit", "continuation", "n_iter"]).apply(stats).reset_index()
    t = t.merge(PAPER, on=["orbit", "continuation", "n_iter"], how="left")
    t = t.sort_values(["orbit", "n_iter", "continuation"], ascending=[False, True, False])
    t.to_csv(path.replace(".csv", "_table3.csv"), index=False)

    pd.set_option("display.width", 220)
    cols = ["orbit", "continuation", "n_iter", "seeds", "paper_err_pct", "err_grid", "err_ray", "median_signed_ray",
            "paper_time_s", "time_s"] + (["invalid", "err_grid_valid", "err_ray_valid"] if verify else [])
    print(t[cols].round(2).to_string(index=False))
    print(f"\ngrid vs ray reference: median {100 * np.median(grid.merge(ray, on=['F', 'branch']).eval('LIM_grid / LIM_ray - 1')):+.1f}%")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "data/phase2/dynin_duffing_v2.csv", "--verify" in sys.argv)
