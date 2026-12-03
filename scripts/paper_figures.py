"""Paper A figures (IEEE, black and white). Every plotted value is read from data/; nothing typed by hand
except the schematic in Fig. 1, which is illustrative.

    .venv/bin/python scripts/paper_figures.py
Writes figures/paper/fig1_method.pdf ... fig5_transient.pdf."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from ferro.model import Params, hopf_r

OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
W1 = 3.5   # IEEE single column, inches
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9, "lines.markersize": 3.5, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
K = "black"


def rH(M1):
    return float(np.atleast_1d(hopf_r(Params(r=8.0, M1=M1)))[0])


def fig1():
    """Schematic: rays from C+, march with step dr, first failure, bisection, LIM ball."""
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    th = np.linspace(0, 2 * np.pi, 400)
    rb = 1.0 + 0.28 * np.cos(3 * th - 0.6) + 0.12 * np.sin(5 * th)       # illustrative boundary
    ax.fill(rb * np.cos(th), rb * np.sin(th), color="0.9", lw=0)
    ax.plot(rb * np.cos(th), rb * np.sin(th), color=K, lw=0.9)
    lim = rb.min(); ax.add_patch(plt.Circle((0, 0), lim, fill=False, ls="--", lw=0.8, color=K))
    for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) + 0.2:
        rr = np.interp(a % (2 * np.pi), th, rb); dr = 0.17
        n = int(rr / dr) + 1; s = dr * np.arange(1, n + 1)
        ax.plot([0, 1.55 * np.cos(a)], [0, 1.55 * np.sin(a)], color="0.55", lw=0.4)
        ax.plot(s[:-1] * np.cos(a), s[:-1] * np.sin(a), "o", mfc="white", mec=K, ms=2.2, mew=0.5)
        ax.plot(s[-1] * np.cos(a), s[-1] * np.sin(a), "x", color=K, ms=3, mew=0.7)
    ax.plot(0, 0, "o", color=K, ms=4); ax.text(0.06, -0.14, r"$C_+$", fontsize=8)
    i = np.argmin(rb); ax.annotate("", xy=(lim * np.cos(th[i]), lim * np.sin(th[i])), xytext=(0, 0),
                                   arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.text(1.62, 0.95, "basin boundary\n(stable manifold of\nthe periodic orbit)", fontsize=6.5, va="top")
    ax.text(1.62, -0.35, "o  returns to $C_+$\n×  first failure\n- -  LIM ball", fontsize=6.5, va="top")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.45, 1.45)
    fig.savefig(f"{OUT}/fig1_method.pdf"); plt.close(fig)


def fig2():
    """Certified LIM vs r/r_H for the four cases, and the sqrt law at M1 = 20."""
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    v = pd.read_csv("data/phase3/ferro_validated.csv"); h = rH(20.0)
    ax.plot(v.r / h, v.LIM_validated, "o-", color=K, mfc=K, label=r"$M_1=20$")
    hp = pd.read_csv("data/paper/audit_hopf.csv")
    ax.plot(hp.r_over_rH, hp.LIM, "o", color=K, mfc=K)
    for case, M1, m, lab in [("M1_0_lorenz", 0.0, "s", r"$M_1=0$ (Lorenz)"), ("M1_5", 5.0, "^", r"$M_1=5$"),
                             ("M1_50", 50.0, "D", r"$M_1=50$")]:
        d = pd.read_csv(f"data/paper/cases/ref_{case}.csv").sort_values("r")
        ax.plot(d.r / rH(M1), d.LIM_ref, m + "-", color=K, mfc="white", lw=0.6, label=lab)
    x = np.linspace(0.86, 1.0, 300)
    ax.plot(x, 3.83 * np.sqrt(np.clip(h - x * h, 0, None)), ":", color=K, lw=0.9, label=r"$3.83\sqrt{r_H-r}$")
    ax.set_xlabel(r"$r/r_H$"); ax.set_ylabel(r"LIM of $C_+$"); ax.set_xlim(0.86, 1.0); ax.set_ylim(0, 3.7)
    ax.legend(loc="lower left", ncol=1)
    fig.savefig(f"{OUT}/fig2_lim.pdf"); plt.close(fig)


def fig3():
    """Error against certified references on the 18 points of M1 = 0, 5, 50 (log scale), per method."""
    rows = []
    for case in ["M1_0_lorenz", "M1_5", "M1_50"]:
        e = pd.read_csv(f"data/paper/cases/est_{case}.csv")
        rows += [("Estimator\n256 + ref.", abs(x)) for x in e.err_pct_N256_refined]
        rows += [("Estimator\n256", abs(x)) for x in e.err_pct_N256_global]
        rows += [("Estimator\n64", abs(x)) for x in e.err_pct_N64_global]
        g = pd.read_csv(f"data/paper/cases/dynin_graded_{case}.csv")
        for cont, it, lab in [(1, 1000, "DynIn+cont.\n1000 it."), (0, 1000, "DynIn\n1000 it."),
                              (1, 100, "DynIn+cont.\n100 it.")]:
            x = g[(g.continuation == cont) & (g.n_iter == it)].err_cert_pct.abs().dropna()
            rows += [(lab, y) for y in x]
    d = pd.DataFrame(rows, columns=["m", "err"]); order = list(dict.fromkeys(d.m))
    fig, ax = plt.subplots(figsize=(W1, 2.2)); rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        y = np.maximum(d.err[d.m == m].to_numpy(), 1e-6)
        ax.plot(i + rng.uniform(-0.18, 0.18, y.size), y, "o", mfc="white", mec="0.35", ms=2.2, mew=0.4)
        ax.plot([i - 0.28, i + 0.28], [y.mean()] * 2, color=K, lw=1.3)
    ax.set_yscale("log"); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=5.8)
    ax.set_ylabel("|error| vs certified LIM (%)"); ax.set_ylim(1e-6, 30)
    ax.axvline(2.5, color="0.6", lw=0.5)
    fig.savefig(f"{OUT}/fig3_accuracy.pdf"); plt.close(fig)


def fig4():
    """LIM and basin stability vs r, each normalised to its value at r = 7.8."""
    b = pd.read_csv("data/paper/basin_stability.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    ax.plot(b.r, b.LIM / b.LIM.iloc[0], "o-", color=K, label="LIM")
    ax.plot(b.r, b.BS_Cplus / b.BS_Cplus.iloc[0], "s--", color=K, mfc="white", label=r"basin stability of $C_+$")
    ax.set_xlabel("$r$"); ax.set_ylabel("value / value at $r=7.8$"); ax.set_ylim(0, 1.05); ax.legend(loc="lower left")
    fig.savefig(f"{OUT}/fig4_bs.pdf"); plt.close(fig)


def fig5():
    """(a) survival of chaotic transients below the coexistence edge; (b) horizon check along worst directions."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 1.9))
    styles = {1.0: "-", 2.0: "--", 4.0: ":", 6.0: "-.", 8.0: (0, (1, 3)), 10.0: (0, (5, 1, 1, 1, 1, 1))}
    for M1, ls in styles.items():
        t = np.sort(np.load(f"data/paper/transient/life_times_M1_{int(M1)}.npy")[:, 1])
        s = 1 - np.arange(1, t.size + 1) / t.size
        a.step(t, np.where(s > 0, s, np.nan), where="post", color=K, ls=ls, lw=0.8, label=f"{int(M1)}")
    a.set_yscale("log"); a.set_xlabel("$t$"); a.set_ylabel("fraction still chaotic"); a.set_xlim(0, 40000)
    a.set_xticks([0, 20000, 40000]); a.set_xticklabels(["0", "2e4", "4e4"]); a.legend(title=r"$M_1$", loc="upper right", fontsize=5.5,
                                                                                    title_fontsize=6, ncol=2)
    hz = pd.read_csv("data/paper/transient/hz.csv")
    for M1, m, src, lab in [(2.0, "s", None, "2"), (6.0, "^", None, "6"), (10.0, "o", 40000.0, "10 (search at 4e4)"),
                            (10.0, "o", 80000.0, "10 (search at 8e4)")]:
        x = hz[hz.M1 == M1] if src != 40000.0 else pd.read_csv("data/paper/transient/hz_M1_10_from_tmin40000.csv")
        # the 4e4-run rows of M1 = 10 were replaced in hz.csv by the 8e4 rerun; kept in the file above
        src = x.from_lim_t_min.max() if src is None else src
        x = x[x.from_lim_t_min == src].sort_values("t_min")
        b.plot(x.t_min, x.LIM_17dirs, m + "-", color=K, mfc=K if src == 80000.0 else "white", lw=0.6, label=lab)
    b.set_xscale("log"); b.set_xlabel(r"horizon $t_{\min}$"); b.set_ylabel("LIM, worst directions")
    b.legend(title=r"$M_1$", fontsize=5.5, title_fontsize=6)
    for x, l in [(a, "(a)"), (b, "(b)")]:
        x.text(0.03, 0.04, l, transform=x.transAxes, fontsize=7)
    fig.tight_layout(w_pad=0.6); fig.savefig(f"{OUT}/fig5_transient.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(); print("wrote", f.__name__)
