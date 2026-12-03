function res = continue_LIM_FP(par0, pname, pvals, xe_fun, cfg, mode)
% Predictor-corrector continuation of the LIM of a fixed point along one
% parameter: Szabo & Habib, Nonlinear Dyn. 114:920 (2026), Algorithm 1,
% fixed-point branch, single solution. Our implementation; their code is not public.
%
%   par0   : struct of system parameters (passed to sistema.m)
%   pname  : name of the continued parameter (field of par)
%   pvals  : parameter values, in continuation order
%   xe_fun : @(par) equilibrium coordinates (row vector) for that parameter set
%   cfg    : struct with fields
%       weight, box_fun (@(xe) spaceboundary), dynin_opts (cell array of
%       name/value pairs passed to DynIn, without spaceboundary/weight/
%       number_of_steps), n_iter (corrector iterations),
%       max_attempts (phase I, default 10), tfinal, tols ([reltol abstol]),
%       r_conv (weighted radius treated as converged in phase I),
%       optional tfinal_fun (@(par, xe) horizon for this parameter value)
%       dynin_opts must NOT contain 'tfinal' (it is passed explicitly).
%   mode   : 'continuation' (predictor + corrector) or 'classical' (plain
%            DynIn at every parameter value, as in the paper's comparison)
%
% Returns struct res with per-parameter LIM, time, predicted values, and
% critical points. Times include the prediction phase.
%
% Documented choices where the paper is not explicit (see matlab/README.md):
%   * Phase I grows the distance from the solution by 10% per attempt,
%     compounding: x0 = xe + (p_prev - xe) * 1.1^k.
%   * Phase II extrapolates with the interpolating polynomial through the
%     last min(4, i-1) LIM values (cubic with 4 points, as the paper's
%     4-point C2 spline; quadratic / linear / constant with fewer).
%   * Phase I trajectories are not fed into DynIn's cell sets.
%   * Undecided trajectories (no convergence within tfinal) count as
%     non-converging, consistent with DynIn's 'automatic', 1.

if nargin < 6, mode = 'continuation'; end
if ~isfield(cfg, 'max_attempts'), cfg.max_attempts = 10; end
n = numel(pvals);
res.pvals = pvals(:);
res.LIM = nan(n,1); res.time = nan(n,1); res.L0 = nan(n,1); res.Lpr = nan(n,1);
res.phaseI_attempts = zeros(n,1); res.p_crit = nan(n, numel(xe_fun(par0)));
res.xe = nan(n, numel(xe_fun(par0)));
p_prev = []; xe_prev = [];

for i = 1:n
    t_step = tic;
    par = par0; par.(pname) = pvals(i);
    xe = xe_fun(par); xe = xe(:)';
    sb = cfg.box_fun(xe);
    cfg_i = cfg;
    if isfield(cfg, 'tfinal_fun')      % horizon scaled to the decay rate (near Hopf points)
        cfg_i.tfinal = cfg.tfinal_fun(par, xe);
    end
    opts = [cfg.dynin_opts, {'weight', cfg.weight, 'spaceboundary', sb, ...
            'number_of_steps', cfg.n_iter, 'check_equilibrium', 0, 'tfinal', cfg_i.tfinal}];

    use_prediction = strcmp(mode, 'continuation') && ~isempty(p_prev) && all(isfinite(p_prev));
    if use_prediction
        % ---- Prediction phase I: re-use the previous critical point ----------
        x0 = p_prev; d_rel = p_prev - xe; L0 = NaN;
        for k = 0:cfg.max_attempts-1
            x0 = xe + d_rel * 1.1^k;
            [conv, xt] = classify_trajectory(x0, xe, par, cfg_i, sb);
            res.phaseI_attempts(i) = k+1;
            if ~conv
                L0 = min(distance_from_xe(xt, xe, cfg.weight));   % first overestimate
                break
            end
        end
        res.L0(i) = L0;
        % ---- Prediction phase II: extrapolate LIM, move along previous direction
        m = min(4, i-1);
        idx = (i-m):(i-1);
        if m >= 2   % centred abscissa keeps polyfit well conditioned
            x_ref = res.pvals(i-1);
            cpoly = polyfit(res.pvals(idx) - x_ref, res.LIM(idx), m-1);
            Lpr = polyval(cpoly, pvals(i) - x_ref);
        else
            Lpr = res.LIM(i-1);
        end
        if ~(Lpr > 0), Lpr = res.LIM(i-1); end
        res.Lpr(i) = Lpr;
        dir_prev = p_prev - xe_prev;
        xIC = xe + Lpr * dir_prev / normweight(dir_prev, cfg.weight);
        % ---- Correction: DynIn started from the prediction -------------------
        [res.LIM(i), OutL] = compute_LIM_FP_cont(xe, par, opts{:}, 'R_init', L0, 'x0_init', xIC);
    else
        [res.LIM(i), OutL] = compute_LIM_FP_cont(xe, par, opts{:});
    end
    res.time(i) = toc(t_step);
    res.p_crit(i,:) = OutL.p_crit;
    res.xe(i,:) = xe;
    if strcmp(mode, 'continuation')
        p_prev = OutL.p_crit; xe_prev = xe;
    end
    fprintf('  %s = %.4f: LIM = %.4f (%.1f s)%s\n', pname, pvals(i), res.LIM(i), res.time(i), ...
        ternary(use_prediction, sprintf(', predicted %.4f, phase-I bound %.4f', res.Lpr(i), res.L0(i)), ''));
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
