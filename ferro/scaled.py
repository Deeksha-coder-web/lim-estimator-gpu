"""Scale-aware settings for the brute-force LIM estimator, so the same algorithm can
be used for both signs of the magnetic term. The ε = −1 windows lie at r ~ 30–150,
where states are ~10x larger than in the ε = +1 reference case (M1 = 20, r ≈ 8).

The settings tuned on the ε = +1 reference were dr = 0.05, r_max = 15, r_far = 40,
there with LIM ≈ 1.2–3.4 and |C+| ≈ 11. Here they are tied to a pilot LIM estimate
L0 and to |C+|: dr = L0/60, r_max = 5 L0, r_far = 10 |C+|."""
import numpy as np
from .gpu_lim import estimate
from .lim_reference import fibonacci_sphere
from .model import convective_point

PROD = dict(esc_mode=1, close_undecided=True, t_min=250.0)


def scaled_kwargs(p, backend="cpu", n_pilot=32):
    xe = convective_point(p); size = float(np.linalg.norm(xe))
    pilot = estimate([p], fibonacci_sphere(n_pilot), backend, np.float64, dr=0.01 * size, r_max=size,
                     r_far=10 * size, **PROD)
    L0 = float(pilot["LIM"][0])
    return dict(dr=L0 / 60.0, r_max=5.0 * L0, r_far=10.0 * size, **PROD), L0


def estimate_scaled(params, dirs, backend="cpu", ftype=np.float64, refined=False, **kw):
    """Run each parameter point with its own scaled settings (same direction set)."""
    from .gpu_lim import estimate_refined
    out = []
    for p in params:
        sk, _ = scaled_kwargs(p, backend)
        sk.update(kw)
        f = estimate_refined if refined else estimate
        out.append(f([p], dirs, backend, ftype, **sk)["LIM"][0])
    return np.array(out)


def scaled_arrays(params, backend="cpu", ftype=np.float64, n_pilot=32, t_min=250.0, pilot_t_min=250.0):
    """Per-point scale-aware settings for ALL points at once (one batched pilot run),
    to pass straight into estimate / estimate_refined:
        estimate(params, dirs, backend, ftype, **scaled_arrays(params, ...))
    Same rule as scaled_kwargs: dr = L0/60, r_max = 5 L0, r_far = 10 |C+|, with the pilot
    at t_min = 250 as in scaled_kwargs (a short pilot can only make dr finer). t_min: horizon
    floor for the main run (scalar or per point; >= 2 500 outside coexistence windows)."""
    size = np.array([np.linalg.norm(convective_point(p)) for p in params])
    pilot = estimate(params, fibonacci_sphere(n_pilot), backend, ftype, dr=0.01 * size, r_max=size,
                     r_far=10 * size, **dict(PROD, t_min=pilot_t_min))
    L0 = pilot["LIM"].astype(float)
    return dict(dr=L0 / 60.0, r_max=5.0 * L0, r_far=10.0 * size, esc_mode=1, close_undecided=True, t_min=t_min)
