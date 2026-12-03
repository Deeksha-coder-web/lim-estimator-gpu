%% run_critpoints.m -- save DynIn's critical points for Lorenz and forced Duffing
% Self-contained (downloads DynIn, writes all files), same settings as
% run_phase2_checks.m / run_duffing.m. Some DynIn LIMs came out below what
% careful reference searches find. For ferro, re-integrating DynIn's critical
% points showed several do not actually escape (invalid values). This repeats
% the check for Lorenz and Duffing. Runtime about 20-25 minutes.
% Output: glim_crit2/results/crit_lorenz.csv and crit_duffing.csv

clear; clc;
root = fullfile(userpath, 'glim_crit2');
cd(userpath);
if isfolder(root)
    warning('off', 'MATLAB:rmpath:DirNotFound'); rmpath(genpath(root)); rmdir(root, 's');
end
mkdir(root);
results = fullfile(root, 'results'); mkdir(results);
info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

%% DynIn from GitHub
zipfile = fullfile(root, 'DynIn.zip');
websave(zipfile, 'https://github.com/GlobalDynamicsRG/DynIn/archive/refs/heads/main.zip');
unzip(zipfile, root);
dynin = fullfile(root, 'DynIn-main', 'DynIn_v1.1.0', 'functions');
assert(isfile(fullfile(dynin, 'compute_LIM_FP.m')), 'DynIn download failed');
addpath(dynin);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% PART 1 -- Lorenz (sigma = 10, b = 8/3, r = 24.10 ... 24.70), fixed point C+
work = fullfile(root, 'lorenz'); mkdir(work);
%% Continuation corrector: DynIn's compute_LIM_FP + three marked additions
src = fileread(fullfile(dynin, 'compute_LIM_FP.m'));
nl = newline;
src = patch_once(src, 'function [R_final,OutL,OutH]=compute_LIM_FP(xe0,par,varargin)', ...
    ['function [R_final,OutL,OutH]=compute_LIM_FP_cont(xe0,par,varargin)' nl ...
     '% DynIn v1.1.0 compute_LIM_FP (G. Habib, GPL-3) + R_init, x0_init, OutL.p_crit for continuation.']);
src = patch_once(src, 'DEFbis_iter_max=5;', ['DEFR_init=NaN; DEFx0_init=[];' nl 'DEFbis_iter_max=5;']);
src = patch_once(src, 'addOptional(p,''bis_iter_max'',DEFbis_iter_max);', ...
    ['addOptional(p,''bis_iter_max'',DEFbis_iter_max);' nl ...
     'addOptional(p,''R_init'',DEFR_init); addOptional(p,''x0_init'',DEFx0_init);']);
src = patch_once(src, 'bis_iter_max=p.Results.bis_iter_max;', ...
    ['bis_iter_max=p.Results.bis_iter_max;' nl 'R_init=p.Results.R_init; x0_init=p.Results.x0_init;']);
src = patch_once(src, 'OutL.R(1)=minimum; % initial value of R', ...
    ['OutL.R(1)=minimum; % initial value of R' nl ...
     'if ~isnan(R_init), OutL.R(1)=min(minimum,R_init); end % [cont]']);
src = patch_once(src, 'OutL.x0(1,:)=randomIC_radius(dim,OutL.R(1),OutL.xe,weight);', ...
    ['OutL.x0(1,:)=randomIC_radius(dim,OutL.R(1),OutL.xe,weight);' nl ...
     'if ~isempty(x0_init), OutL.x0(1,:)=x0_init(:).''; end % [cont]' nl]);
src = patch_once(src, 'R_final=OutL.R(end);', ...
    ['pts_div=[OutH.vd; OutH.vdout]; % [cont] critical point' nl ...
     'if isempty(pts_div), OutL.p_crit=nan(1,dim); else' nl ...
     '[~,i_crit]=min(distance_from_xe(pts_div,OutL.xe,weight)); OutL.p_crit=pts_div(i_crit,:); end' nl ...
     'R_final=OutL.R(end);']);
write_text(fullfile(work, 'compute_LIM_FP_cont.m'), src);

%% Files written verbatim from the project repository (matlab/continuation, matlab/ferro)
write_lines(fullfile(work, 'continue_LIM_FP.m'), {
 'function res = continue_LIM_FP(par0, pname, pvals, xe_fun, cfg, mode)'
 '% Predictor-corrector continuation of the LIM of a fixed point along one'
 '% parameter: Szabo & Habib, Nonlinear Dyn. 114:920 (2026), Algorithm 1,'
 '% fixed-point branch, single solution. Our implementation; their code is not public.'
 '%'
 '%   par0   : struct of system parameters (passed to sistema.m)'
 '%   pname  : name of the continued parameter (field of par)'
 '%   pvals  : parameter values, in continuation order'
 '%   xe_fun : @(par) equilibrium coordinates (row vector) for that parameter set'
 '%   cfg    : struct with fields'
 '%       weight, box_fun (@(xe) spaceboundary), dynin_opts (cell array of'
 '%       name/value pairs passed to DynIn, without spaceboundary/weight/'
 '%       number_of_steps), n_iter (corrector iterations),'
 '%       max_attempts (phase I, default 10), tfinal, tols ([reltol abstol]),'
 '%       r_conv (weighted radius treated as converged in phase I),'
 '%       optional tfinal_fun (@(par, xe) horizon for this parameter value)'
 '%       dynin_opts must NOT contain ''tfinal'' (it is passed explicitly).'
 '%   mode   : ''continuation'' (predictor + corrector) or ''classical'' (plain'
 '%            DynIn at every parameter value, as in the paper''s comparison)'
 '%'
 '% Returns struct res with per-parameter LIM, time, predicted values, and'
 '% critical points. Times include the prediction phase.'
 '%'
 '% Documented choices where the paper is not explicit (see matlab/README.md):'
 '%   * Phase I grows the distance from the solution by 10% per attempt,'
 '%     compounding: x0 = xe + (p_prev - xe) * 1.1^k.'
 '%   * Phase II extrapolates with the interpolating polynomial through the'
 '%     last min(4, i-1) LIM values (cubic with 4 points, as the paper''s'
 '%     4-point C2 spline; quadratic / linear / constant with fewer).'
 '%   * Phase I trajectories are not fed into DynIn''s cell sets.'
 '%   * Undecided trajectories (no convergence within tfinal) count as'
 '%     non-converging, consistent with DynIn''s ''automatic'', 1.'
 ''
 'if nargin < 6, mode = ''continuation''; end'
 'if ~isfield(cfg, ''max_attempts''), cfg.max_attempts = 10; end'
 'n = numel(pvals);'
 'res.pvals = pvals(:);'
 'res.LIM = nan(n,1); res.time = nan(n,1); res.L0 = nan(n,1); res.Lpr = nan(n,1);'
 'res.phaseI_attempts = zeros(n,1); res.p_crit = nan(n, numel(xe_fun(par0)));'
 'res.xe = nan(n, numel(xe_fun(par0)));'
 'p_prev = []; xe_prev = [];'
 ''
 'for i = 1:n'
 '    t_step = tic;'
 '    par = par0; par.(pname) = pvals(i);'
 '    xe = xe_fun(par); xe = xe(:)'';'
 '    sb = cfg.box_fun(xe);'
 '    cfg_i = cfg;'
 '    if isfield(cfg, ''tfinal_fun'')      % horizon scaled to the decay rate (near Hopf points)'
 '        cfg_i.tfinal = cfg.tfinal_fun(par, xe);'
 '    end'
 '    opts = [cfg.dynin_opts, {''weight'', cfg.weight, ''spaceboundary'', sb, ...'
 '            ''number_of_steps'', cfg.n_iter, ''check_equilibrium'', 0, ''tfinal'', cfg_i.tfinal}];'
 ''
 '    use_prediction = strcmp(mode, ''continuation'') && ~isempty(p_prev) && all(isfinite(p_prev));'
 '    if use_prediction'
 '        % ---- Prediction phase I: re-use the previous critical point ----------'
 '        x0 = p_prev; d_rel = p_prev - xe; L0 = NaN;'
 '        for k = 0:cfg.max_attempts-1'
 '            x0 = xe + d_rel * 1.1^k;'
 '            [conv, xt] = classify_trajectory(x0, xe, par, cfg_i, sb);'
 '            res.phaseI_attempts(i) = k+1;'
 '            if ~conv'
 '                L0 = min(distance_from_xe(xt, xe, cfg.weight));   % first overestimate'
 '                break'
 '            end'
 '        end'
 '        res.L0(i) = L0;'
 '        % ---- Prediction phase II: extrapolate LIM, move along previous direction'
 '        m = min(4, i-1);'
 '        idx = (i-m):(i-1);'
 '        if m >= 2   % centred abscissa keeps polyfit well conditioned'
 '            x_ref = res.pvals(i-1);'
 '            cpoly = polyfit(res.pvals(idx) - x_ref, res.LIM(idx), m-1);'
 '            Lpr = polyval(cpoly, pvals(i) - x_ref);'
 '        else'
 '            Lpr = res.LIM(i-1);'
 '        end'
 '        if ~(Lpr > 0), Lpr = res.LIM(i-1); end'
 '        res.Lpr(i) = Lpr;'
 '        dir_prev = p_prev - xe_prev;'
 '        xIC = xe + Lpr * dir_prev / normweight(dir_prev, cfg.weight);'
 '        % ---- Correction: DynIn started from the prediction -------------------'
 '        [res.LIM(i), OutL] = compute_LIM_FP_cont(xe, par, opts{:}, ''R_init'', L0, ''x0_init'', xIC);'
 '    else'
 '        [res.LIM(i), OutL] = compute_LIM_FP_cont(xe, par, opts{:});'
 '    end'
 '    res.time(i) = toc(t_step);'
 '    res.p_crit(i,:) = OutL.p_crit;'
 '    res.xe(i,:) = xe;'
 '    if strcmp(mode, ''continuation'')'
 '        p_prev = OutL.p_crit; xe_prev = xe;'
 '    end'
 '    fprintf(''  %s = %.4f: LIM = %.4f (%.1f s)%s\n'', pname, pvals(i), res.LIM(i), res.time(i), ...'
 '        ternary(use_prediction, sprintf('', predicted %.4f, phase-I bound %.4f'', res.Lpr(i), res.L0(i)), ''''));'
 'end'
 'end'
 ''
 'function s = ternary(c, a, b)'
 'if c, s = a; else, s = b; end'
 'end'});
write_lines(fullfile(work, 'classify_trajectory.m'), {
 'function [conv, xt] = classify_trajectory(x0, xe, par, cfg, spaceboundary)'
 '% Integrate one trajectory (ode45, same tolerances as DynIn) and decide whether'
 '% it converges to the fixed point xe.'
 '%   conv = true  : entered the ball of weighted radius cfg.r_conv around xe'
 '%   conv = false : left the phase-space box (decided), or did not converge by'
 '%                  cfg.tfinal (undecided; counts as non-converging, like DynIn'
 '%                  ''automatic'',1)'
 '% xt: points whose distance bounds the LIM. All trajectory samples for a decided'
 '% escape; only x0 for an undecided trajectory, whose tail may still be converging'
 '% (PHASE2_FINDINGS section 9).'
 ''
 'dim = numel(xe);'
 'lo = spaceboundary(1:dim); hi = spaceboundary(dim+1:2*dim);'
 'if sqrt(sum(cfg.weight(:) .* (x0(:) - xe(:)).^2)) < cfg.r_conv   % already inside: the event would never fire'
 '    conv = true; xt = x0(:)''; return'
 'end'
 'ev = @(t, x) events(x, xe, cfg.weight, cfg.r_conv, lo, hi);'
 'opt = odeset(''RelTol'', cfg.tols(1), ''AbsTol'', cfg.tols(2), ''Events'', ev);'
 '[~, xt, ~, ~, ie] = ode45(@(t, x) sistema(t, x, par), [0 cfg.tfinal], x0(:), opt);'
 'conv = ~isempty(ie) && ie(end) == 1;'
 'if isempty(ie)                % undecided'
 '    xt = x0(:)'';'
 'end'
 'end'
 ''
 'function [value, isterminal, direction] = events(x, xe, w, r_conv, lo, hi)'
 'd = sqrt(sum(w(:) .* (x(:) - xe(:)).^2));'
 'value = [d - r_conv; min([x(:) - lo(:); hi(:) - x(:)])];'
 'isterminal = [1; 1];'
 'direction = [-1; -1];'
 'end'});
write_lines(fullfile(work, 'sistema.m'), {
 'function xprime = sistema(t, x, par)'
 '% Generalized Lorenz model for ferroconvection (Laroze et al. 2013, eqs. 16-18;'
 '% Jayalatha et al. 2026, eqs. 26-28), canonical form of ferro/model.py:'
 '%   A'' = sigma (B - A) + eps Q B C,   Q = sigma m / (pi r)'
 '%   B'' = r A - B - A C'
 '%   C'' = A B - b C'
 '% par: sigma, r, b, m (= M13), eps (+1 published, -1 re-derived).'
 'Q = par.eps * par.sigma * par.m / (pi * par.r);'
 'xprime = [par.sigma * (x(2) - x(1)) + Q * x(2) * x(3);'
 '          par.r * x(1) - x(2) - x(1) * x(3);'
 '          x(1) * x(2) - par.b * x(3)];'
 'end'});
write_lines(fullfile(work, 'sys_solver.m'), {
 'function x=sys_solver(Ts,x0,par,tols)'
 '    % Set tolerances for ODE45'
 '    option=odeset(''RelTol'', tols(1), ''AbsTol'', tols(2));'
 '    [~,x]=ode45 (@(t,xt) sistema(t,xt,par), [0 Ts], x0, option);'
 'end'});
write_lines(fullfile(work, 'xe_convective.m'), {
 'function xe = xe_convective(par)'
 '% Convective equilibrium with A > 0 (see ferro/model.py: fixed_points).'
 '% Solves (r - C)(sigma + q C) = sigma, q = eps*sigma*m/(pi r), for 0 < C < r.'
 'q = par.eps * par.sigma * par.m / (pi * par.r);'
 'if q == 0'
 '    C = par.r - 1;'
 'else'
 '    C = roots([-q, q*par.r - par.sigma, par.sigma*(par.r - 1)]);'
 '    C = real(C(abs(imag(C)) < 1e-12 & real(C) > 0 & real(C) < par.r));'
 '    C = min(C);   % the branch connected to onset at r = 1'
 'end'
 'A = sqrt(par.b * C / (par.r - C));'
 'xe = [A, (par.r - C) * A, C];'
 'end'});

cd(work);
assert(startsWith(which('sys_solver'), work), 'wrong sys_solver on the path');
assert(startsWith(which('sistema'), work), 'wrong sistema on the path');
% Lorenz = the generalized model with m = 0 (no magnetic coupling)
parL = struct('sigma', 10, 'b', 8/3, 'eps', 1, 'r', 24.5, 'm', 0);
assert(norm(xe_convective(parL) - [sqrt(8/3*23.5), sqrt(8/3*23.5), 23.5]) < 1e-9, 'Lorenz equilibrium');
cfg.weight = [1 1 1];
cfg.box_fun = @(xe) [xe - 10, xe + 10];
cfg.tfinal = 2000;
cfg.tfinal_fun = @(par, xe) max(2000, 4*log(100) / decay_rate(par, xe));
cfg.tols = [1e-6 1e-6];
cfg.r_conv = 0.04;
cfg.dynin_opts = {'plot_results', 0, 'plot_results_final', 0, 'discr', 701, ...
    'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
    'type_x0', 2, 'automatic', 1};
rL = 24.10:0.05:24.70;
rows = [];
for it = [100 1000]                      % classical, r = 24.5 only
    for s = 1:3
        rng(s); cfg.n_iter = it;
        fprintf('\n[Lorenz classical, %d iterations, seed %d]\n', it, s);
        res = continue_LIM_FP(parL, 'r', 24.5, @xe_convective, cfg, 'classical');
        rows = [rows; 0, it, s, res.pvals, res.LIM, res.p_crit, res.xe]; %#ok<AGROW>
    end
end
for s = 1:2                              % continuation sweeps, 100 iterations
    rng(s); cfg.n_iter = 100;
    fprintf('\n[Lorenz continuation, 100 iterations, seed %d]\n', s);
    res = continue_LIM_FP(parL, 'r', rL, @xe_convective, cfg, 'continuation');
    k = numel(rL);
    rows = [rows; ones(k,1), 100*ones(k,1), s*ones(k,1), res.pvals, res.LIM, res.p_crit, res.xe]; %#ok<AGROW>
end
TL = array2table(rows, 'VariableNames', {'continuation','n_iter','seed','r','LIM','pA','pB','pC','xeA','xeB','xeC'});
writetable(TL, fullfile(results, 'crit_lorenz.csv'));
fprintf('\nSaved %s\n', fullfile(results, 'crit_lorenz.csv'));
clear cfg

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% PART 2 -- forced Duffing (zeta = 0.05, omega = 1.1), periodic orbits INR / IR
cd(root);
work = fullfile(root, 'duffing'); mkdir(work);
%% Continuation corrector: DynIn's compute_LIM_HEPO + marked additions
src = fileread(fullfile(dynin, 'compute_LIM_HEPO.m'));
nl = newline;
src = patch_once(src, 'function [R_final,OutL,OutH]=compute_LIM_HEPO(xe0,par,varargin)', ...
    ['function [R_final,OutL,OutH]=compute_LIM_HEPO_cont(xe0,par,varargin)' nl ...
     '% DynIn v1.1.0 compute_LIM_HEPO (GPL-3) + R_init, x0_init, x0_phase for continuation.']);
src = patch_once(src, 'DEFbis_iter_max=5;', ['DEFR_init=NaN; DEFx0_init=[]; DEFx0_phase=1;' nl 'DEFbis_iter_max=5;']);
src = patch_once(src, 'addOptional(p,''bis_iter_max'',DEFbis_iter_max);', ...
    ['addOptional(p,''bis_iter_max'',DEFbis_iter_max);' nl ...
     'addOptional(p,''R_init'',DEFR_init); addOptional(p,''x0_init'',DEFx0_init); addOptional(p,''x0_phase'',DEFx0_phase);']);
src = patch_once(src, 'bis_iter_max=p.Results.bis_iter_max;', ...
    ['bis_iter_max=p.Results.bis_iter_max;' nl ...
     'R_init=p.Results.R_init; x0_init=p.Results.x0_init; x0_phase=p.Results.x0_phase;']);
src = patch_once(src, 'OutL.R(1)=minimum; % initial value of R', ...
    ['OutL.R(1)=minimum; % initial value of R' nl ...
     'if ~isnan(R_init), OutL.R(1)=min(minimum,R_init); end % [cont]']);
src = patch_once(src, 'OutL.x0(1,end) = OutL.xe(phase_IC,end);', ...
    ['OutL.x0(1,end) = OutL.xe(phase_IC,end);' nl ...
     'if ~isempty(x0_init) % [cont] first IC from the predictor, in the section of its phase' nl ...
     '    phase_IC = x0_phase; OutL.x0(1,1:dim) = x0_init(1:dim); OutL.x0(1,end) = OutL.xe(phase_IC,end);' nl ...
     'end']);
write_text(fullfile(work, 'compute_LIM_HEPO_cont.m'), src);

%% Files from the project repository (matlab/duffing)
write_lines(fullfile(work, 'continue_LIM_HEPO.m'), {
 'function res = continue_LIM_HEPO(par0, pname, pvals, orbit_fun, cfg, mode)'
 '% Predictor-corrector continuation of the LIM of a periodic orbit of a'
 '% periodically forced system: Szabo & Habib (2026), Algorithm 1, periodic-orbit'
 '% branch. Our implementation (theirs is not public), on top of DynIn''s'
 '% compute_LIM_HEPO (patched copy compute_LIM_HEPO_cont: R_init, x0_init, x0_phase).'
 '%'
 '%   orbit_fun(par) -> [x v], the orbit point at phase 0 (t = 0) for that parameter'
 '%   cfg: weight, Nt, spaceboundary, n_iter, tfinal, tols, dynin_opts (no tfinal,'
 '%        number_of_steps, weight, Nt, spaceboundary), max_attempts (default 10),'
 '%        conv_tol (stroboscopic distance treated as converged, phase I)'
 '%   mode: ''continuation'' or ''classical'''
 '%'
 '% Phase handling: DynIn samples the orbit at Nt phases t_J = (J-1) T/Nt; the'
 '% critical point carries its time, so its phase is J = mod(round(t/Ts), Nt) + 1.'
 '% Prediction is done in the section of that phase, as in the paper (Sec. 2.1:'
 '% "for periodically excited systems this critical point ... defines a critical'
 '% time section too").'
 ''
 'if nargin < 6, mode = ''continuation''; end'
 'if ~isfield(cfg, ''max_attempts''), cfg.max_attempts = 10; end'
 'n = numel(pvals);'
 'res.pvals = pvals(:); res.LIM = nan(n,1); res.time = nan(n,1);'
 'res.L0 = nan(n,1); res.Lpr = nan(n,1); res.phase = nan(n,1);'
 'res.pcrit = nan(n,3);'
 'p_prev = []; S_prev = []; J_prev = [];'
 'opts_base = [cfg.dynin_opts, {''weight'', cfg.weight, ''Nt'', cfg.Nt, ...'
 '    ''spaceboundary'', cfg.spaceboundary, ''number_of_steps'', cfg.n_iter, ''tfinal'', cfg.tfinal}];'
 ''
 'for i = 1:n'
 '    t_step = tic;'
 '    par = par0; par.(pname) = pvals(i);'
 '    T = par.T; Ts = T / cfg.Nt;'
 '    x00 = orbit_fun(par);'
 '    S = orbit_phases(x00, par, cfg);            % Nt x 2, orbit point at each phase'
 '    use_prediction = strcmp(mode, ''continuation'') && ~isempty(p_prev) && ...'
 '        norm(p_prev - S_prev(J_prev,:)) > 1e-6;'
 '    if use_prediction'
 '        J = J_prev;'
 '        % ---- phase I: start from the previous critical point, push outward by 10%'
 '        d_rel = p_prev - S(J,:); L0 = NaN;'
 '        for k = 0:cfg.max_attempts-1'
 '            x0 = S(J,:) + d_rel * 1.1^k;'
 '            [conv, Lk] = classify_periodic(x0, J, S, par, cfg);'
 '            if ~conv, L0 = Lk; break; end'
 '        end'
 '        res.L0(i) = L0;'
 '        % ---- phase II: extrapolate the LIM, keep the previous relative direction'
 '        m = min(4, i-1); idx = (i-m):(i-1);'
 '        if m >= 2'
 '            xr = res.pvals(i-1);'
 '            Lpr = polyval(polyfit(res.pvals(idx) - xr, res.LIM(idx), m-1), pvals(i) - xr);'
 '        else'
 '            Lpr = res.LIM(i-1);'
 '        end'
 '        if ~(Lpr > 0), Lpr = res.LIM(i-1); end'
 '        res.Lpr(i) = Lpr;'
 '        dir_prev = p_prev - S_prev(J,:);'
 '        xIC = S(J,:) + Lpr * dir_prev / normweight(dir_prev, cfg.weight);'
 '        [res.LIM(i), OutL] = compute_LIM_HEPO_cont([x00, 0], par, opts_base{:}, ...'
 '            ''R_init'', L0, ''x0_init'', xIC, ''x0_phase'', J);'
 '    else'
 '        [res.LIM(i), OutL] = compute_LIM_HEPO_cont([x00, 0], par, opts_base{:});'
 '    end'
 '    res.time(i) = toc(t_step);'
 '    pc = OutL.point_crit;'
 '    J_crit = mod(round(pc(end) / Ts), cfg.Nt) + 1;'
 '    res.phase(i) = J_crit;'
 '    res.pcrit(i,:) = pc(1:3);   % [x v t] of DynIn''s critical point'
 '    if strcmp(mode, ''continuation'')'
 '        p_prev = pc(1:2); S_prev = S; J_prev = J_crit;'
 '    end'
 '    fprintf(''  %s = %.4f: LIM = %.4f (%.1f s)%s\n'', pname, pvals(i), res.LIM(i), res.time(i), ...'
 '        ternary(use_prediction, sprintf('', predicted %.4f, phase-I bound %.4f'', res.Lpr(i), res.L0(i)), ''''));'
 'end'
 'end'
 ''
 'function S = orbit_phases(x00, par, cfg)'
 'Ts = par.T / cfg.Nt;'
 'opt = odeset(''RelTol'', cfg.tols(1), ''AbsTol'', cfg.tols(2));'
 '[~, X] = ode45(@(t, x) sistema(t, x, par), (0:cfg.Nt) * Ts, x00(:), opt);'
 'S = X(1:cfg.Nt, :);'
 'end'
 ''
 'function s = ternary(c, a, b)'
 'if c, s = a; else, s = b; end'
 'end'});
write_lines(fullfile(work, 'classify_periodic.m'), {
 'function [conv, L] = classify_periodic(x0, J, S, par, cfg)'
 '% Integrate from x0 at phase J (time (J-1) T/Nt) and decide whether the'
 '% trajectory converges to the periodic orbit sampled by S (Nt x 2).'
 '%   conv : distance to the orbit point of the same phase < cfg.conv_tol'
 '%   L    : an upper bound on the LIM when conv is false:'
 '%          - decided non-converging (distance no longer shrinking over a block of'
 '%            length tfinal): smallest same-phase distance along the trajectory,'
 '%            DynIn''s periodic-orbit measure (every point of it fails to converge)'
 '%          - still undecided after cfg.max_blocks blocks: the start distance only.'
 '%            The closest approach of a trajectory that may still be converging is'
 '%            NOT a bound (PHASE2_FINDINGS section 9).'
 'if ~isfield(cfg, ''max_blocks''), cfg.max_blocks = 10; end'
 'Nt = cfg.Nt; Ts = par.T / Nt;'
 'K = ceil(cfg.tfinal / Ts);'
 'opt = odeset(''RelTol'', cfg.tols(1), ''AbsTol'', cfg.tols(2));'
 'w = cfg.weight(:)'';'
 'x = x0(:); j0 = J - 1; dmin = inf; d_prev = inf;'
 'L = sqrt(sum(w .* (x0(:)'' - S(J,:)).^2));'
 'for blk = 1:cfg.max_blocks'
 '    t0 = j0 * Ts;'
 '    [~, X] = ode45(@(t, y) sistema(t, y, par), t0 + (0:K) * Ts, x, opt);'
 '    ph = mod(j0 + (0:size(X,1)-1)'', Nt) + 1;'
 '    d = sqrt(sum(w .* (X - S(ph,:)).^2, 2));'
 '    dmin = min(dmin, min(d));'
 '    if d(end) < cfg.conv_tol'
 '        conv = true; return'
 '    end'
 '    if d(end) > 0.9 * d_prev            % no longer shrinking: settled elsewhere'
 '        conv = false; L = dmin; return'
 '    end'
 '    d_prev = d(end); x = X(end,:)''; j0 = j0 + K;'
 'end'
 'conv = false;                            % undecided: start distance only'
 'end'});
write_lines(fullfile(work, 'sistema.m'), {
 'function xprime = sistema(t, x, par)'
 '% Forced Duffing oscillator with negative linear stiffness'
 '% (Szabo & Habib 2026, eq. 1):  x'''' + 2 zeta x'' - x + x^3 = F cos(omega t)'
 'xprime = [x(2);'
 '          -2*par.zeta*x(2) + x(1) - x(1)^3 + par.F*cos(par.omega*t)];'
 'end'});
write_lines(fullfile(work, 'sys_solver_HEPO.m'), {
 'function [t, x] = sys_solver_HEPO(t0, tend, x0, par, tols)'
 '% Solver interface expected by DynIn''s compute_LIM_HEPO for a smooth forced system.'
 '% IMPORTANT: DynIn''s functions/ folder ships a sys_solver_HEPO.m written for an'
 '% impact (flight/stance) oscillator; this local file must shadow it.'
 'option = odeset(''RelTol'', tols(1), ''AbsTol'', tols(2));'
 '[t, x] = ode45(@(tt, xt) sistema(tt, xt, par), [t0 tend], x0(:), option);'
 'end'});

cd(work);
assert(startsWith(which('sys_solver_HEPO'), work), 'wrong sys_solver_HEPO on the path');
assert(startsWith(which('sistema'), work), 'wrong sistema on the path');
ORB = [  % F, branch (0 = INR, 1 = IR), x0, v0 at phase 0 (Python shooting, Newton-converged)
    0.008, 0, 1.0099132365667, 0.00154584228564565;
    0.012, 0, 1.01485738506689, 0.00233841713927594;
    0.016, 0, 1.01979593694856, 0.00314541855389984;
    0.02, 0, 1.02473091388923, 0.00396790300141599;
    0.024, 0, 1.02966433702318, 0.00480698562579649;
    0.028, 0, 1.03459823719373, 0.00566384766845757;
    0.032, 0, 1.03953466555027, 0.0065397447299028;
    0.036, 0, 1.04447570465137, 0.0074360160221473;
    0.04, 0, 1.0494234802528, 0.00835409479515466;
    0.044, 0, 1.05438017398312, 0.00929552015597048;
    0.048, 0, 1.05934803714026, 0.0102619505439977;
    0.052, 0, 1.06432940588303, 0.0112551791817724;
    0.056, 0, 1.06932671814288, 0.0122771518914615;
    0.06, 0, 1.07434253264812, 0.013329987757325;
    0.064, 0, 1.07937955053882, 0.0144160032297683;
    0.068, 0, 1.08444064016122, 0.0155377404153073;
    0.072, 0, 1.0895288657762, 0.0166980004905159;
    0.076, 0, 1.09464752110541, 0.0178998834323587;
    0.08, 0, 1.09980016889141, 0.0191468355947273;
    0.084, 0, 1.1049906879836, 0.0204427071133716;
    0.088, 0, 1.1102233299178, 0.021791821735485;
    0.092, 0, 1.11550278757948, 0.0231990625134256;
    0.096, 0, 1.12083427940582, 0.0246699779776542;
    0.1, 0, 1.12622365379919, 0.0262109150666235;
    0.104, 0, 1.13167752016921, 0.0278291874832623;
    0.108, 0, 1.13720341556445, 0.0295332916531137;
    0.112, 0, 1.14281001964237, 0.0313331877013865;
    0.116, 0, 1.14850743649407, 0.033240670888841;
    0.12, 0, 1.15430757085161, 0.0352698715420423;
    0.124, 0, 1.16022464069917, 0.0374379418734546;
    0.128, 0, 1.16627589240478, 0.0397660221089106;
    0.132, 0, 1.17248262610977, 0.0422806374152683;
    0.136, 0, 1.17887171429358, 0.045015784400332;
    0.14, 0, 1.18547793962353, 0.0480161714040983;
    0.144, 0, 1.19234776895267, 0.0513424963027036;
    0.148, 0, 1.19954581923866, 0.0550805726895829;
    0.152, 0, 1.20716682348052, 0.0593583813564731;
    0.156, 0, 1.21536021314157, 0.0643814523714198;
    0.16, 0, 1.22438885476179, 0.0705183050174931;
    0.164, 0, 1.23480816859662, 0.078564005538138;
    0.168, 0, 1.24837125630965, 0.091090118378985;
    0.064, 1, 0.569103629378594, 0.419919146478437;
    0.068, 1, 0.51077197962078, 0.370834775053638;
    0.072, 1, 0.47295962602201, 0.336687578005065;
    0.076, 1, 0.444968892472966, 0.310362494129426;
    0.08, 1, 0.422847338343191, 0.289030829025408;
    0.084, 1, 0.404630864105274, 0.27120366036139;
    0.088, 1, 0.389187982072208, 0.255981036665463;
    0.092, 1, 0.375804959650549, 0.2427711806184;
    0.096, 1, 0.364002778106397, 0.231161987303354;
    0.1, 1, 0.353445016806978, 0.220854192849295;
    0.104, 1, 0.343887021771819, 0.211623376631835;
    0.108, 1, 0.335145868603654, 0.203296884226723;
    0.112, 1, 0.327081646954323, 0.195739079717022;
    0.116, 1, 0.31958529481925, 0.188841530180232;
    0.12, 1, 0.312570411468058, 0.182516252071564;
    0.124, 1, 0.305967586016777, 0.17669093361142];

par0 = struct('zeta', 0.05, 'omega', 1.1, 'F', 0.1, 'branch', 0);
par0.T = 2*pi/par0.omega;
orbit_fun = @(par) ORB(abs(ORB(:,1) - par.F) < 1e-9 & ORB(:,2) == par.branch, 3:4);
cfg.weight = [1 1]; cfg.Nt = 30; cfg.spaceboundary = [-5 -5 5 5];
cfg.tfinal = 300; cfg.tols = [1e-8 1e-8];
cfg.conv_tol = 1e-3;
cfg.dynin_opts = {'discr', 701, 'type_x0', 2, 'automatic', 1, 't0', 0, 'check_per', 1, ...
    'plot_results', 0, 'plot_results_final', 0};
% Same seeds and sweeps as run_duffing.m where the suspicious values appeared
% (MATLAB's rng makes them repeat exactly), plus classical runs at the points
% where DynIn was below the reference.
jobs = { % branch, mode, iterations, seed, F values ([] = whole branch)
    0, 'continuation',  20, 1, [];
    0, 'continuation', 100, 1, [];
    1, 'continuation',  20, 2, [];
    1, 'continuation', 100, 1, [];
    0, 'classical',    100, 2, [0.156 0.160 0.164 0.168];
    1, 'classical',    100, 1, [0.064 0.096 0.100 0.104 0.112];
    1, 'classical',    100, 2, [0.064 0.096 0.100 0.104 0.112]};
rows = [];
for j = 1:size(jobs, 1)
    [branch, mode, it, s, Fv] = jobs{j, :};
    if isempty(Fv), Fv = ORB(ORB(:,2) == branch, 1)'; end
    par0.branch = branch; cfg.n_iter = it; rng(s);
    fprintf('\n[Duffing %s, %s, %d iterations, seed %d]\n', ternary(branch==0,'INR','IR'), mode, it, s);
    res = continue_LIM_HEPO(par0, 'F', Fv, orbit_fun, cfg, mode);
    k = numel(Fv);
    rows = [rows; branch*ones(k,1), strcmp(mode,'continuation')*ones(k,1), it*ones(k,1), s*ones(k,1), ...
            res.pvals, res.LIM, res.pcrit, res.phase]; %#ok<AGROW>
end
TD = array2table(rows, 'VariableNames', {'branch','continuation','n_iter','seed','F','LIM','px','pv','pt','phase'});
writetable(TD, fullfile(results, 'crit_duffing.csv'));
fprintf('\nSaved %s\nSaved %s\nPlease send both CSV files.\n', fullfile(results, 'crit_lorenz.csv'), fullfile(results, 'crit_duffing.csv'));
cd(root);

%% local functions
function s = patch_once(s, old, new)
n = numel(strfind(s, old));
assert(n == 1, 'patch anchor found %d times: %s', n, old);
s = strrep(s, old, new);
end

function write_text(fname, txt)
fid = fopen(fname, 'w'); fwrite(fid, txt); fclose(fid);
end

function write_lines(fname, lines)
fid = fopen(fname, 'w'); fprintf(fid, '%s\n', lines{:}); fclose(fid);
end

function d = decay_rate(par, xe)
% |max Re(eigenvalue)| of the Jacobian at the convective equilibrium
q = par.eps * par.sigma * par.m / (pi * par.r);
A = xe(1); B = xe(2); C = xe(3);
J = [-par.sigma, par.sigma + q*C, q*B; par.r - C, -1, -A; B, A, -par.b];
d = abs(max(real(eig(J))));
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
