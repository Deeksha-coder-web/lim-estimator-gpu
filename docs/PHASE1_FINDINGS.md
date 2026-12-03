# Phase 1 findings (2026-10-01)

Code: `ferro/` (model, SymPy derivation, dynamics, sweeps), tests: `tests/` (23 passing),
data: `data/phase1/`, figures: `figures/phase1_*.png`.
Regenerate:
```
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/phase1_compute.py && .venv/bin/python scripts/phase1_plot.py
```

## 1. Canonical model

Re-derived from the PDEs by Galerkin projection (`ferro/galerkin.py`):

    A' = σ (B − A) + ε Q B C,   Q = σ m / (π r)
    B' = r A − B − A C
    C' = A B − b C

- b = 4π²/(π²+k²)
- m = M13 = πk²M1M3 / (π² + k²(1+M1)M3); always 0 ≤ m < π
- σ = Pr · V1(V, k), with V1 = 1 − V/2 + V²(1/3 − 1/(2π²) + 4k²/q⁴) for profile f = 1 − z at O(V²)
- r = Ra/Ra_s, so r = 1 is the onset of convection.

What the derivation confirmed:
- **Finlayson's Ra_s is reproduced exactly.** This also shows the earlier "(1+M1)M3 vs 1+M1M3" concern was a PDF text-extraction artifact. The two papers agree.
- **Variable viscosity is only a Prandtl-number rescaling in this truncation.** The model is exactly Laroze's model with Pr → Pr·V1, once r is measured from the V-dependent onset. The independent parameters are (σ, r, m, b), not (Pr, V, M1, M3, k, r).
- **EPJ Plus (2026) eq. (25) gives a different V1**, namely (1 − V + V² + V²/π²) − 2V²(π² − a²). Its last term doesn't scale consistently with the wavenumber. Its onset also sits at r1 = V1² instead of r1 = 1, which suggests r1 is normalized inconsistently.

## 2. The sign of the magnetic nonlinearity (ε) — UNRESOLVED, decisive

- Laroze et al. (2013) eq. (16) and EPJ Plus (2026) eq. (26) have **ε = +1**.
- Re-deriving the Kelvin body force gives **ε = −1**. The derivation uses the exact identity curl(μ0 M ∇|H|) = μ0 ∇M × ∇|H| = −μ0 K ∇T × ∇|H|, with linear magnetization M = M0 + χ(H − H0) − K(T − T0).
- Two independent derivations agree on ε = −1: the Galerkin code, and a direct symbolic check of the curl.
- The physical reading of ε = −1: convection flattens the interior temperature gradient (a3 < 0). That weakens the gradient-driven magnetic body force, so the magnetic nonlinearity *stabilizes* steady convection.

**Located (2026-10-01, from clean page images of Laroze et al. 2013):**
- Their ODEs (13)–(16) are a correct Galerkin projection of their PDE (6) *as printed*. My code with the printed sign reproduces ε = +1 exactly; this is a test.
- But eq. (6) does not follow from their own eq. (2) with their force Σ = Π1 ẑ + M1(∇θ)(∂zφ), Π1 = (1+M1)θ − M1∂zφ.
  - Taking the curl of Σ gives −(1+M1)θ_x + M1φ_xz + M1(θ_xφ_zz − θ_zφ_xz).
  - The vorticity equation is P⁻¹d_t∇²ψ = ∇⁴ψ − Ra·curl(Σ).
  - That reproduces the *linear* terms of (6) exactly, but gives the nonlinear term with a **minus** sign. Eq. (6) prints a plus.
- So the disagreement is a single sign in the step from (2) to (6). Their Σ agrees with my independent Kelvin-force derivation.
- The check can be done by hand in about 10 lines.

Consequences (P = 10, M3 = 1.1, k = π/√2):

| quantity | ε = +1 (published) | ε = −1 (re-derived) |
|---|---|---|
| Hopf point r_c, M1 = 0 / 5 / 10 / 20 | 24.74 / 11.10 / 9.77 / **9.01** | 24.74 / 150.2 / none / none |
| chaos onset, M1 = 20 | **r = 7.80** (Laroze: 7.8) | no chaos for r ≤ 120 |
| bifurcation diagram, M1 = 20 | matches Laroze Fig. 5: windows near 45 and 50, and 75–85; chaos suppressed above ~116 | steady convection throughout |
| coexistence window, M1 = 0 / 5 / 10 / 20 / 30 | ≈24.1–24.6 / 9.8–11.0 / 8.6–9.6 / **7.8–9.0** / 7.6–8.6 | Lorenz row only |

With ε = +1 the code reproduces Laroze et al. quantitatively, so the numerics are validated. Whether ε = +1 is *physically correct* is a modelling question this project cannot settle alone.

What depends on ε:
- **ε = +1:** the magnetic field widens the "linearly stable but fragile" window. It is about 1.2 units wide at M1 = 20, compared with 0.68 for Lorenz, and the window moves to much lower r. That's a strong story for Paper B.
- **ε = −1:** chaos and the fragile window vanish for moderate M1. The ferroconvection physics story for Paper B would collapse in this truncation.

**Action:** take this to the mentor. Two outcomes are possible:
- (a) The mentor confirms the sign and its derivation, for example a convention I've reconstructed wrongly from the garbled PDF text. Then we proceed with ε = +1.
- (b) The sign is an error. Then that is itself a publishable correction, and Paper B needs a different fragile regime.

**Paper A (method and benchmark) is unaffected:** it can use the ε = +1 model as published, and Lorenz.

## 3. Other discrepancies to raise (EPJ Plus 2026)
- Eq. (25), V1: see §1.
- Existence condition r1 > 2V1 vs. onset at r1 = V1² (inconsistent normalization of r1).
- The text says rigid boundaries, but eq. (16) uses stress-free conditions.
- Eq. (23) uses A1 (the magnetic amplitude symbol) where the flow amplitude A appears to be meant.
- Q = Pr·M/(π r1) depends on r1, so sweeps at fixed M1 and M3 also vary Q. This is correct, but it should be stated.

**Lyapunov map at r = 7.8 (cf. Laroze Fig. 10):**
- With ε = +1, the chaotic region (upper right of the (M3, M1) plane) has the right shape and location: chaos for large M1 and M3, regular for small.
- Our boundary is sharp. Laroze describe a *diffuse* transition with repeated chaos/regular alternation, e.g. at M1 = 10 across M3.
- Likely causes: our coarser grid (ΔM1 = 0.5, ΔM3 = 0.1 vs their 0.1 and 0.05), shorter averaging (1.5×10⁵ steps), a single initial condition, and long chaotic transients near the boundary (their Fig. 12).
- So this is partial agreement. A finer re-run is needed before quoting this map.
- With ε = −1 there is no chaos anywhere on the map.

## 4. Caveat fixes (2026-10-01)

**(a) Transients in the coexistence map.** Every flagged cell was re-tested with t = 2×10⁴ (10× longer), recording the finite-time Lyapunov exponent of the initial conditions that didn't settle.
- ε = +1: of 389 flagged cells, 374 were confirmed and 15 turned out to be transients.
- ε = −1: of 6 flagged cells, 5 were confirmed and 1 was a transient.
- Confirmed windows (ε = +1, LLE of the coexisting attractor 0.44–0.76):

  | M1 | window in r |
  |---|---|
  | 0 | 23.8–24.6 |
  | 5 | 10.0–11.0 |
  | 10 | 8.6–9.6 |
  | 20 | **7.8–9.0** |
  | 30 | 7.6–8.6 |

- Residual issue: the M1 = 0 cells at r = 23.8–24.0 lie below Lorenz's exact edge (24.06), where the lifetime of transient chaos diverges. No finite horizon resolves them. Phase 3 must report such cells as *undecided*, and window edges carry ±1 grid cell.

**(b) Laroze Fig. 10/11 agreement.** Re-run as Fig. 11 cuts (r = 7.8, ΔM3 = 0.01, 10⁶-step averaging); see `figures/phase1_lle_cuts.png`.
- M1 = 5: no chaos.
- M1 = 10: 11 regular↔chaotic switches, concentrated at M3 ≈ 4.55–4.8. That's the diffuse transition Laroze describe, though in a narrower M3 band than their text suggests.
- M1 = 20: an almost direct transition at M3 ≈ 1.07.
- So the agreement is now qualitative-to-good. The coarse map's sharp edge came from its resolution.

**(c) Periodic-orbit continuation** (`ferro/continuation.py`): pseudo-arclength shooting in (x₀, T, r), branching off the Hopf point. It is validated on Lorenz:
- the branch starts at 24.737
- the UPO is saddle-type
- the homoclinic end is estimated at r_hom = 13.9145, against the literature value 13.926
- the fitted decay rate 2.58 matches the weak stable eigenvalue b = 8/3

Ferroconvection results:

| case | Hopf point r_H | homoclinic end r_hom |
|---|---|---|
| ε = +1, M1 = 20 | 9.007 | 6.97 |
| ε = +1, M1 = 5 | 11.10 | 8.05 |
| ε = −1, M1 = 1 | 41.5 | ≈ 19.9 |

So for ε = +1, M1 = 20, the unstable periodic orbit bounds the basin of C± throughout the coexistence window. Its stable manifold is the basin boundary the LIM will hit.

**(d) Higher-mode truncation** (`ferro/multimode.py`): a general (P, N) Galerkin model from the same PDEs, in the x-reflection-symmetric subspace. Its Lorenz-mode subset reproduces the 3-mode model exactly for both ε (tested). Results below in §5.

## 5. Truncation check — results

Hopf point of the steady-convection branch vs truncation (P = 10, M3 = 1.1, k = π/√2, r-grid 0.25, r ≤ 60):

| modes (P, N) | ε=+1, M1=0 | ε=+1, M1=20 | ε=−1, M1=20 |
|---|---|---|---|
| 3 (Lorenz) | 24.75 | 9.25 | none |
| 20 (2,4) | 37.0 | 9.5 | 35.75 |
| 42 (3,6) | 22.5 | 6.75 | 32.5 |
| 72 (4,8) | 46.0 | 10.75 | 24.75 |
| 110 (5,10) | 36.75 | 9.25 | 23.75 |
| 156 (6,12) | 46.75 | 9.75 | 27.75 |
| 272 (8,16) | 44.5 | 9.5 | none ≤ 60 |
| 420 (10,20) | 41.5 | 9.5 | none ≤ 60 |

- **ε = +1, M1 = 20 converges to r ≈ 9.5**, close to the 3-mode value of 9.0. The strong magnetic lowering of the secondary instability is robust to truncation.
- **The no-field case does not match Lorenz.** It sits at r ≈ 41–45, not 24.74. In large truncations the instability is a different oscillatory mode, dominated by ψ(2,1) and ψ(1,2), which the 3-mode model can't represent. This is the known unreliability of the Lorenz truncation.
- **ε = −1 is unsettled.** It goes from no instability (3 modes) to 24–36 (20–156 modes) to none below 60 (272 and more).
- **Not checked:** whether a coexisting attractor (the fragile window) survives in large truncations. Also, the multimode model is 2D, stress-free and roll-symmetric, so it excludes mean flow. It is a better approximation, not the truth.

**Phase 1 frozen here (2026-10-01).** Downstream phases use the published model (ε = +1), which is validated against Laroze et al. (2013), together with Lorenz. The sign and truncation questions are open items for the mentor and go in the paper's limitations.

## 6. Caveats
- **Long transients contaminate the coexistence map.** With 8 initial conditions and t = 2000, some cells near the lower edge of the window are long chaotic transients, not true coexistence. For example, M1 = 0 at r = 23.6–24.0 sits below Lorenz's 24.06 edge. Phase 3 classification must flag these as undecided.
- Continuation is done analytically: fixed points are closed-form and Hopf points come from eigenvalues. BifurcationKit/AUTO are not installed (no Julia). *(Superseded: periodic-orbit continuation was done afterwards, §4(c).)*
- *(Superseded: the higher-mode truncation was done afterwards, §5.)* The ε question and truncation artifacts both bear on the physics claims.

> **Note (2026-10-03):** the "none" entries for the ε = −1 Hopf point above come from a search limited to r ≤ 300. The Hopf point exists, at r = 379 for M1 = 10 (`EPS_MINUS_FINDINGS.md` §2). The ε = +1 copy in `archive_eps_plus/` is left unchanged.

> **Update (2026-10-03), ε = −1, from `EPS_MINUS_FINDINGS.md`:**
> - The statement in §2 that "chaos and the fragile window vanish for moderate M1" with ε = −1 is **not correct**. It came from scans limited to r ≤ 30–300.
> - With ε = −1 the coexistence window exists at every M1 tested (0–5), just below a Hopf point that moves to high r: 32.6 at M1 = 0.5, 150 at M1 = 5, 379 at M1 = 10. The window is narrow (~0.5–2.5% of r_H).
> - A certified LIM comparison of both signs at M1 = 5 is in §4–5 there.

> **Further evidence on the sign (2026-10-03):**
> - The same authors' 2022 paper (Kanchana, …, Laroze, Siddheshwar, Chaos 32, 083129) writes the vorticity equation with the **minus** sign on the nonlinear magnetic term, their eqs. (14)/(20). That is consistent with the curl of the force, i.e. ε = −1.
> - Yet their 3-mode ODE (37) is numerically identical to the ε = +1 model.
> - See `EPS_MINUS_FINDINGS.md` §7.

> **Independent confirmation (2026-10-03):** Russell, Blennerhassett & Stiles (Proc. R. Soc. A 455, 1999), an independent group using the equations of Stiles et al. 1992 / Blennerhassett et al. 1991, write the nonlinear magnetic term with the sign that corresponds to **ε = −1**. The evidence table is in `EPS_MINUS_FINDINGS.md` (§9 and its summary).
