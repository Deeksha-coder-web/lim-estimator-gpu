"""Phase 1 figures from data/phase1/*.npz -> figures/phase1_*.png."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data" / "phase1", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Reference palette (dataviz skill): categorical slots 1-2, diverging blue<->red.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"published": "#2a78d6", "rederived": "#eb6834"}
LABEL = {"published": "published sign (+Q·B·C)", "rederived": "re-derived sign (−Q·B·C)"}
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f7c4b0", "#e34948", "#9b1c1c"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def hopf():
    d = np.load(DATA / "hopf_vs_M1.npz")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name in ("published", "rederived"):
        ax.plot(d["M1"], d[name], color=SERIES[name], label=LABEL[name])
    ax.axhline(24.7368, color=INK2, lw=1, ls="--")
    ax.text(39.5, 25.3, "Lorenz r_H = 24.74", ha="right", color=INK2, fontsize=9)
    ax.plot([20], [9.1], marker="o", ms=8, mfc="none", mec=INK, mew=1.5, ls="none",
            label="Laroze et al. (2013): r_c ≈ 9.1")
    ax.set(xlabel="M1 (magnetic buoyancy number)", ylabel="Hopf point r_c of convective state",
           title="Secondary (Hopf) instability of steady convection\nP = 10, M3 = 1.1, k = π/√2",
           ylim=(0, 40))
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "phase1_hopf_vs_M1.png", dpi=160)


def bif():
    d = np.load(DATA / "bif_M1_20.npz")
    r = d["r"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for col, name in enumerate(("published", "rederived")):
        mx = d[f"maxima_{name}"]
        rr = np.repeat(r, mx.shape[1]).reshape(mx.shape)
        ok = np.isfinite(mx)
        axes[0, col].scatter(rr[ok], np.abs(mx[ok]), s=0.15, color=SERIES[name], lw=0, rasterized=True)
        axes[0, col].set(title=LABEL[name], ylabel="maxima of |A|")
        lle = d[f"lle_{name}"]
        axes[1, col].plot(r, lle, color=SERIES[name], lw=1)
        axes[1, col].axhline(0, color=INK2, lw=0.8)
        axes[1, col].set(xlabel="r = Ra / Ra_s", ylabel="largest Lyapunov exp.")
    fig.suptitle("Bifurcation diagram and largest Lyapunov exponent, M1 = 20, M3 = 1.1, P = 10 "
                 "(cf. Laroze et al. 2013, Fig. 5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "phase1_bifurcation_M1_20.png", dpi=160)


def lle_map():
    d = np.load(DATA / "lle_M1_M3_r7.8.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    # Clip at +-0.5 so the chaotic (positive) range stays readable; values beyond are saturated.
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5)
    for ax, name in zip(axes, ("published", "rederived")):
        im = ax.pcolormesh(d["M3"], d["M1"], d[name], cmap=DIVERGING, norm=norm, shading="auto",
                           rasterized=True)
        ax.set(title=LABEL[name], xlabel="M3"); ax.grid(False)
    axes[0].set_ylabel("M1")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, extend="both")
    cb.set_label("largest Lyapunov exponent (red = chaotic)")
    fig.suptitle("Chaos map at r = 7.8, P = 10 (cf. Laroze et al. 2013, Fig. 10)", fontsize=11)
    fig.savefig(FIG / "phase1_lle_M1_M3.png", dpi=160, bbox_inches="tight")


def coexist():
    d = np.load(DATA / "coexistence_r_M1.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    # 0 = conduction only / no convective FP, 1 = FP stable & all ICs reach it,
    # 2 = FP unstable (other attractor only), 3 = coexistence (FP stable, some ICs elsewhere)
    cmap = matplotlib.colors.ListedColormap(["#f0efec", "#86b6ef", "#f7c4b0", "#9b1c1c"])
    for ax, name in zip(axes, ("published", "rederived")):
        st, fr = d[f"stable_{name}"], d[f"frac_{name}"]
        if f"refined_off_{name}" in d:  # keep only cells still off C+- at t = 2e4
            fr = np.where(st & (fr > 0), d[f"refined_off_{name}"], fr)
        cls = np.where(st & (fr == 0), 1, np.where(~st, 2, 3))
        ax.pcolormesh(d["r"], d["M1"], cls, cmap=cmap, vmin=-0.5, vmax=3.5, shading="auto",
                      rasterized=True)
        ax.set(title=LABEL[name], xlabel="r = Ra / Ra_s"); ax.grid(False)
    axes[0].set_ylabel("M1")
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in zip(
        cmap.colors[1:], ["steady convection only", "steady convection unstable",
                          "coexistence: stable steady convection + other attractor"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Where linearly stable convection coexists with another attractor\n"
                 "M3 = 1.1, P = 10; 8 initial conditions, t = 2e3, flagged cells re-tested to t = 2e4",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "phase1_coexistence_r_M1.png", dpi=160, bbox_inches="tight")


def lle_cuts():
    d = np.load(DATA / "lle_cuts_r7.8.npz")
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.5), sharex=True)
    for k, (ax, M1) in enumerate(zip(axes, d["M1"])):
        ax.plot(d["M3"], d["published"][k], color=SERIES["published"], lw=1)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(f"LLE, M1 = {M1:g}")
    axes[-1].set_xlabel("M3")
    axes[0].set_title("Largest Lyapunov exponent vs M3 at r = 7.8, published sign "
                      "(cf. Laroze et al. 2013, Fig. 11)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "phase1_lle_cuts.png", dpi=160)


if __name__ == "__main__":
    for j in sys.argv[1:] or ["hopf", "bif", "lle_map", "coexist", "lle_cuts"]:
        if (DATA / {"hopf": "hopf_vs_M1.npz", "bif": "bif_M1_20.npz",
                    "lle_map": "lle_M1_M3_r7.8.npz", "coexist": "coexistence_r_M1.npz",
                    "lle_cuts": "lle_cuts_r7.8.npz"}[j]).exists():
            globals()[j]()
            print("wrote", j)
