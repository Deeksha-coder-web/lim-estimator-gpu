function res = continue_LIM_HEPO(par0, pname, pvals, orbit_fun, cfg, mode)
% Predictor-corrector continuation of the LIM of a periodic orbit of a
% periodically forced system: Szabo & Habib (2026), Algorithm 1, periodic-orbit
% branch. Our implementation (theirs is not public), on top of DynIn's
% compute_LIM_HEPO (patched copy compute_LIM_HEPO_cont: R_init, x0_init, x0_phase).
%
%   orbit_fun(par) -> [x v], the orbit point at phase 0 (t = 0) for that parameter
%   cfg: weight, Nt, spaceboundary, n_iter, tfinal, tols, dynin_opts (no tfinal,
%        number_of_steps, weight, Nt, spaceboundary), max_attempts (default 10),
%        conv_tol (stroboscopic distance treated as converged, phase I)
%   mode: 'continuation' or 'classical'
%
% Phase handling: DynIn samples the orbit at Nt phases t_J = (J-1) T/Nt; the
% critical point carries its time, so its phase is J = mod(round(t/Ts), Nt) + 1.
% Prediction is done in the section of that phase, as in the paper (Sec. 2.1:
% "for periodically excited systems this critical point ... defines a critical
% time section too").

if nargin < 6, mode = 'continuation'; end
if ~isfield(cfg, 'max_attempts'), cfg.max_attempts = 10; end
n = numel(pvals);
res.pvals = pvals(:); res.LIM = nan(n,1); res.time = nan(n,1);
res.L0 = nan(n,1); res.Lpr = nan(n,1); res.phase = nan(n,1);
p_prev = []; S_prev = []; J_prev = [];
opts_base = [cfg.dynin_opts, {'weight', cfg.weight, 'Nt', cfg.Nt, ...
    'spaceboundary', cfg.spaceboundary, 'number_of_steps', cfg.n_iter, 'tfinal', cfg.tfinal}];

for i = 1:n
    t_step = tic;
    par = par0; par.(pname) = pvals(i);
    T = par.T; Ts = T / cfg.Nt;
    x00 = orbit_fun(par);
    S = orbit_phases(x00, par, cfg);            % Nt x 2, orbit point at each phase
    use_prediction = strcmp(mode, 'continuation') && ~isempty(p_prev) && ...
        norm(p_prev - S_prev(J_prev,:)) > 1e-6;
    if use_prediction
        J = J_prev;
        % ---- phase I: start from the previous critical point, push outward by 10%
        d_rel = p_prev - S(J,:); L0 = NaN;
        for k = 0:cfg.max_attempts-1
            x0 = S(J,:) + d_rel * 1.1^k;
            [conv, Lk] = classify_periodic(x0, J, S, par, cfg);
            if ~conv, L0 = Lk; break; end
        end
        res.L0(i) = L0;
        % ---- phase II: extrapolate the LIM, keep the previous relative direction
        m = min(4, i-1); idx = (i-m):(i-1);
        if m >= 2
            xr = res.pvals(i-1);
            Lpr = polyval(polyfit(res.pvals(idx) - xr, res.LIM(idx), m-1), pvals(i) - xr);
        else
            Lpr = res.LIM(i-1);
        end
        if ~(Lpr > 0), Lpr = res.LIM(i-1); end
        res.Lpr(i) = Lpr;
        dir_prev = p_prev - S_prev(J,:);
        xIC = S(J,:) + Lpr * dir_prev / normweight(dir_prev, cfg.weight);
        [res.LIM(i), OutL] = compute_LIM_HEPO_cont([x00, 0], par, opts_base{:}, ...
            'R_init', L0, 'x0_init', xIC, 'x0_phase', J);
    else
        [res.LIM(i), OutL] = compute_LIM_HEPO_cont([x00, 0], par, opts_base{:});
    end
    res.time(i) = toc(t_step);
    pc = OutL.point_crit;
    J_crit = mod(round(pc(end) / Ts), cfg.Nt) + 1;
    res.phase(i) = J_crit;
    if strcmp(mode, 'continuation')
        p_prev = pc(1:2); S_prev = S; J_prev = J_crit;
    end
    fprintf('  %s = %.4f: LIM = %.4f (%.1f s)%s\n', pname, pvals(i), res.LIM(i), res.time(i), ...
        ternary(use_prediction, sprintf(', predicted %.4f, phase-I bound %.4f', res.Lpr(i), res.L0(i)), ''));
end
end

function S = orbit_phases(x00, par, cfg)
Ts = par.T / cfg.Nt;
opt = odeset('RelTol', cfg.tols(1), 'AbsTol', cfg.tols(2));
[~, X] = ode45(@(t, x) sistema(t, x, par), (0:cfg.Nt) * Ts, x00(:), opt);
S = X(1:cfg.Nt, :);
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
