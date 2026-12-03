"""Brute-force LIM estimator for fixed points of the generalized Lorenz model
(ferroconvection / Lorenz), written once and compiled for both CPU and GPU.

Algorithm (Phase 3 plan, PHASE2_FINDINGS.md section 4):
  * one work item = (parameter point, direction); for each, march the radius
    outward in steps dr until the first trajectory that does not converge,
    then bisect inside that bracket (n_bisect halvings)
  * every escaping trajectory also gives an upper bound through its closest
    approach to the equilibrium (the information DynIn exploits); undecided
    trajectories do not (their tail may be converging; PHASE2_FINDINGS §9)
  * LIM(p) = min over directions of min(escape radius, closest approach)
  * classification: converged = entered the ball conv_tol around xe;
    escaped = crossed to the other side of A = 0 (towards C-) or left a ball of
    radius r_far; undecided = neither within n_steps -> counted as escaped
    (conservative) and reported
  * fixed-step RK4; horizon per parameter point (scaled with 1/|Re lambda|)

The numerical core uses scalars only (no array allocation), so the same source
compiles as numba.njit (CPU, "CPU brute force" benchmark arm) and as a CUDA
device function (GPU arm). Precision is chosen when the kernels are built:
FP64 for ground truth, FP32 for production (to be validated against FP64).
"""

import math

import numpy as np
from numba import cuda, njit, prange


def _make_core(jit, ftype, esc_mode=1, close_undecided=False):
    """Build the scalar core (rhs, RK4, classify, ray search) for one target.

    esc_mode 1 (default): escaped = settled on the mirror state C- = (-A, -B, C)
                          (the model is symmetric under A, B -> -A, -B), or left
                          a ball of radius r_far.
    esc_mode 0 (legacy, WRONG for this model): escaped as soon as A changes sign.
                          The basins of C+ and C- are intertwined: trajectories
                          that cross A = 0 can return and converge to C+
                          (PHASE3_FINDINGS, audit 2026-10-02).
    close_undecided: also take the closest approach of trajectories still undecided
                          at the horizon (e.g. on the chaotic attractor), but only if
                          they end farther than half their start radius from xe: a
                          near-boundary start can linger near the UPO and still be
                          settling at the horizon (found for eps = -1, r = 147, where
                          such a tail at 0.08 from xe gave a false LIM). Check by
                          horizon independence.
    """
    half, sixth, two = ftype(0.5), ftype(1.0 / 6.0), ftype(2.0)

    @jit
    def step(a, b, c, sig, r, bb, q, dt):
        # generalized Lorenz: A' = sig(B-A) + q B C, B' = rA - B - AC, C' = AB - bb C
        k1a = sig * (b - a) + q * b * c
        k1b = r * a - b - a * c
        k1c = a * b - bb * c
        a2 = a + half * dt * k1a; b2 = b + half * dt * k1b; c2 = c + half * dt * k1c
        k2a = sig * (b2 - a2) + q * b2 * c2
        k2b = r * a2 - b2 - a2 * c2
        k2c = a2 * b2 - bb * c2
        a3 = a + half * dt * k2a; b3 = b + half * dt * k2b; c3 = c + half * dt * k2c
        k3a = sig * (b3 - a3) + q * b3 * c3
        k3b = r * a3 - b3 - a3 * c3
        k3c = a3 * b3 - bb * c3
        a4 = a + dt * k3a; b4 = b + dt * k3b; c4 = c + dt * k3c
        k4a = sig * (b4 - a4) + q * b4 * c4
        k4b = r * a4 - b4 - a4 * c4
        k4c = a4 * b4 - bb * c4
        return (a + sixth * dt * (k1a + two * k2a + two * k3a + k4a),
                b + sixth * dt * (k1b + two * k2b + two * k3b + k4b),
                c + sixth * dt * (k1c + two * k2c + two * k3c + k4c))

    @jit
    def classify(a, b, c, xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far):
        """Returns (code, closest approach, final distance, closest point a, b, c).
        code: 1 converged, 0 escaped, -1 undecided."""
        da, db, dc = a - xa, b - xb, c - xc
        dmin = math.sqrt(da * da + db * db + dc * dc)
        wa, wb, wc = a, b, c
        for _ in range(n_steps):
            a, b, c = step(a, b, c, sig, r, bb, q, dt)
            da, db, dc = a - xa, b - xb, c - xc
            d = math.sqrt(da * da + db * db + dc * dc)
            if d < dmin:
                dmin = d
                wa, wb, wc = a, b, c
            if d < conv_tol:
                return 1, dmin, d, wa, wb, wc
            if d > r_far:
                return 0, dmin, d, wa, wb, wc
            if esc_mode == 1:
                ma, mb, mc = a + xa, b + xb, c - xc
                if ma * ma + mb * mb + mc * mc < conv_tol * conv_tol:
                    return 0, dmin, d, wa, wb, wc
            elif a * xa < 0:
                return 0, dmin, d, wa, wb, wc
        return -1, dmin, d, wa, wb, wc

    @jit
    def ray(xa, xb, xc, ua, ub, uc, sig, r, bb, q, dt, n_steps, conv_tol, r_far, dr, r_max, n_bisect):
        """(escape radius, closest escaping approach, n undecided, witness a, b, c) along u.
        The witness is the point that sets min(escape radius, closest approach): the start
        at the escape radius, or the closest point of the trajectory that set `close`."""
        lo = ftype(0.0)
        hi = ftype(-1.0)
        close = ftype(1e30)
        cwa, cwb, cwc = xa, xb, xc
        und = 0
        rad = dr
        while rad <= r_max:
            code, dm, de, pa, pb, pc = classify(xa + rad * ua, xb + rad * ub, xc + rad * uc,
                                                xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far)
            if code == -1:
                und += 1
            if code != 1:
                # closest approach from decided escapes; from undecided ones only if
                # requested AND clearly away from xe at the horizon (de > rad / 2):
                # a trajectory still settling has a tail near xe, which is no bound
                if (code == 0 or (close_undecided and de > half * rad)) and dm < close:
                    close = dm
                    cwa, cwb, cwc = pa, pb, pc
                hi = rad
                break
            lo = rad
            rad += dr
        if hi < 0:
            return ftype(1e30), close, und, cwa, cwb, cwc
        for _ in range(n_bisect):
            mid = half * (lo + hi)
            code, dm, de, pa, pb, pc = classify(xa + mid * ua, xb + mid * ub, xc + mid * uc,
                                                xa, xb, xc, sig, r, bb, q, dt, n_steps, conv_tol, r_far)
            if code == -1:
                und += 1
            if code == 1:
                lo = mid
            else:
                hi = mid
                if (code == 0 or (close_undecided and de > half * mid)) and dm < close:
                    close = dm
                    cwa, cwb, cwc = pa, pb, pc
        if close < hi:
            return hi, close, und, cwa, cwb, cwc
        return hi, close, und, xa + hi * ua, xb + hi * ub, xc + hi * uc

    return ray


# ---------------------------------------------------------------- CPU target
def make_cpu(ftype=np.float64, esc_mode=1, close_undecided=False):
    ray = _make_core(njit(cache=False, fastmath=False), ftype, esc_mode, close_undecided)

    @njit(parallel=True)
    def run(P, XE, D, NSTEP, SC, dt, conv_tol, n_bisect, esc, close, und, W):
        n_p, n_d = P.shape[0], D.shape[1]
        # interleave parameter points across the index space: prange hands each thread
        # a contiguous block, so points with long horizons (near Hopf) would all land
        # on one thread otherwise
        for idx in prange(n_p * n_d):
            i, j = idx % n_p, idx // n_p
            e, c, u, wa, wb, wc = ray(XE[i, 0], XE[i, 1], XE[i, 2], D[i, j, 0], D[i, j, 1], D[i, j, 2],
                                      P[i, 0], P[i, 1], P[i, 2], P[i, 3], dt, NSTEP[i], conv_tol, SC[i, 0],
                                      SC[i, 1], SC[i, 2], n_bisect)
            esc[i, j] = e
            close[i, j] = c
            und[i, j] = u
            W[i, j, 0] = wa
            W[i, j, 1] = wb
            W[i, j, 2] = wc

    return run


# ---------------------------------------------------------------- GPU target
def make_gpu(ftype=np.float64, esc_mode=1, close_undecided=False):
    ray = _make_core(cuda.jit(device=True), ftype, esc_mode, close_undecided)

    @cuda.jit
    def run(P, XE, D, NSTEP, SC, dt, conv_tol, n_bisect, esc, close, und, W):
        idx = cuda.grid(1)
        n_p, n_d = P.shape[0], D.shape[1]
        if idx >= n_p * n_d:
            return
        i = idx // n_d
        j = idx - i * n_d
        e, c, u, wa, wb, wc = ray(XE[i, 0], XE[i, 1], XE[i, 2], D[i, j, 0], D[i, j, 1], D[i, j, 2],
                                  P[i, 0], P[i, 1], P[i, 2], P[i, 3], dt, NSTEP[i], conv_tol, SC[i, 0],
                                  SC[i, 1], SC[i, 2], n_bisect)
        esc[i, j] = e
        close[i, j] = c
        und[i, j] = u
        W[i, j, 0] = wa
        W[i, j, 1] = wb
        W[i, j, 2] = wc

    return run


_KERNELS = {}


def _kernel(backend, ftype, esc_mode=1, close_undecided=False):
    key = (backend, np.dtype(ftype).name, esc_mode, close_undecided)
    if key not in _KERNELS:
        make = make_cpu if backend == "cpu" else make_gpu
        _KERNELS[key] = make(ftype, esc_mode, close_undecided)
    return _KERNELS[key]


def estimate(params, dirs, backend="cpu", ftype=np.float64, dt=0.005, conv_tol=0.05, r_far=40.0,
             dr=0.05, r_max=15.0, n_bisect=25, t_min=2500.0, horizon_factor=4.0 * math.log(100.0),
             threads_per_block=128, esc_mode=1, close_undecided=False):
    """LIM of the A > 0 convective equilibrium for each Params in `params`.

    dirs: (n_dirs, 3) shared by all parameter points, or (n_p, n_dirs, 3) per point.
    r_far, dr, r_max, t_min: scalars, or arrays of length n_p (per-point settings,
    e.g. scale-aware ones from ferro/scaled.py, so all points run in one launch).
    Returns dict with LIM (n_p,), per-ray escape radii and closest approaches
    (n_p, n_dirs), undecided counts, and the horizons used.
    """
    from .model import convective_point, eigenvalues

    P = np.array([p.vector() for p in params], dtype=ftype)
    XE = np.array([convective_point(p) for p in params], dtype=ftype)
    decay = np.array([abs(np.max(eigenvalues(convective_point(p), p).real)) for p in params])
    n_p0 = len(params)
    t_max = np.maximum(np.broadcast_to(np.asarray(t_min, float), (n_p0,)), horizon_factor / decay)
    NSTEP = np.ceil(t_max / dt).astype(np.int64)
    n_p = len(params)
    D = np.asarray(dirs, dtype=ftype)
    if D.ndim == 2:
        D = np.broadcast_to(D, (n_p,) + D.shape)
    D = np.ascontiguousarray(D)
    n_d = D.shape[1]
    esc = np.zeros((n_p, n_d), ftype)
    close = np.zeros((n_p, n_d), ftype)
    und = np.zeros((n_p, n_d), np.int64)
    W = np.zeros((n_p, n_d, 3), ftype)
    SC = np.ascontiguousarray(np.stack([np.broadcast_to(np.asarray(x, float), (n_p,)) for x in (r_far, dr, r_max)],
                                       axis=1).astype(ftype))
    args = (ftype(dt), ftype(conv_tol), np.int64(n_bisect))
    if backend == "cpu":
        _kernel("cpu", ftype, esc_mode, close_undecided)(P, XE, D, NSTEP, SC, *args, esc, close, und, W)
    else:
        kern = _kernel("gpu", ftype, esc_mode, close_undecided)
        blocks = (n_p * n_d + threads_per_block - 1) // threads_per_block
        d_esc, d_close, d_und, d_W = cuda.to_device(esc), cuda.to_device(close), cuda.to_device(und), cuda.to_device(W)
        kern[blocks, threads_per_block](cuda.to_device(P), cuda.to_device(XE), cuda.to_device(D),
                                        cuda.to_device(NSTEP), cuda.to_device(SC), *args, d_esc, d_close, d_und, d_W)
        esc, close, und, W = d_esc.copy_to_host(), d_close.copy_to_host(), d_und.copy_to_host(), d_W.copy_to_host()
    lim = np.minimum(esc, close).min(axis=1)
    return dict(LIM=lim.astype(np.float64), esc=esc, close=close, undecided=und, t_max=t_max,
                witness=W.astype(np.float64))


def _cone(axis, n, half_angle, rng):
    """n unit vectors uniformly distributed in the cone of given half angle around axis."""
    z = rng.uniform(np.cos(half_angle), 1.0, n)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    s = np.sqrt(1 - z * z)
    local = np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)
    a = axis / np.linalg.norm(axis)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, t); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return local[:, 0:1] * e1 + local[:, 1:2] * e2 + local[:, 2:3] * a


def estimate_refined(params, dirs, backend="cpu", ftype=np.float64, n_rounds=3, n_best=8,
                     n_local=32, angle0=0.3, shrink=0.5, seed=0, **kw):
    """Global pass with `dirs`, then `n_rounds` of local refinement: for every
    parameter point, n_local new directions in a cone around each of its n_best
    best directions so far (cone half angle angle0, multiplied by `shrink` each round).
    The narrow escape region next to a shrinking unstable orbit (near Hopf) is
    missed by any fixed direction set; this finds it.

    Returns the dict of `estimate` for the global pass plus LIM (refined), LIM_global,
    LIM_rounds (n_rounds+1, n_p) and the best direction per point.
    """
    rng = np.random.default_rng(seed)
    n_p = len(params)
    out = estimate(params, dirs, backend, ftype, **kw)
    D_all = np.broadcast_to(np.asarray(dirs, float), (n_p,) + np.shape(dirs)).copy()
    score = np.minimum(out["esc"], out["close"]).astype(float)
    W_all = out["witness"]
    hist = [score.min(axis=1)]
    und = out["undecided"].sum(axis=1)
    angle = angle0
    for _ in range(n_rounds):
        new = np.empty((n_p, n_best * n_local, 3))
        for i in range(n_p):
            best = np.argsort(score[i])[:n_best]
            new[i] = np.concatenate([_cone(D_all[i, b], n_local, angle, rng) for b in best])
        o = estimate(params, new, backend, ftype, **kw)
        D_all = np.concatenate([D_all, new], axis=1)
        score = np.concatenate([score, np.minimum(o["esc"], o["close"]).astype(float)], axis=1)
        W_all = np.concatenate([W_all, o["witness"]], axis=1)
        und = und + o["undecided"].sum(axis=1)
        hist.append(score.min(axis=1))
        angle *= shrink
    out = dict(out)
    out["LIM_global"] = hist[0]
    out["LIM"] = hist[-1]
    out["LIM_rounds"] = np.array(hist)
    out["best_dir"] = D_all[np.arange(n_p), score.argmin(axis=1)]
    out["best_witness"] = W_all[np.arange(n_p), score.argmin(axis=1)]
    out["undecided_total"] = und
    return out
