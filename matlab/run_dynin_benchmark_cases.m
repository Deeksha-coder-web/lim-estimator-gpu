%% run_dynin_benchmark_cases.m -- DynIn and DynIn + Szabo-Habib continuation on four benchmark cases
% Same DynIn settings, files and continuation code as run_ferro_baseline.m (the M1 = 20 baseline).
% Ferroconvection, published sign eps = +1, M3 = 1.1, Pr = 10, k = pi/sqrt(2); LIM of the convective state C+.
%   M1_0_lorenz : M1 = 0 (classical Lorenz), r = 24.1 ... 24.6       (r_H = 24.7368)
%   M1_5        : M1 = 5,  r/r_H = 0.92 ... 0.99                    (r_H = 11.1018)
%   M1_50       : M1 = 50, r/r_H = 0.90 ... 0.98                    (r_H = 8.5149)
%   M1_20_dense : M1 = 20, r = 7.80 : 0.01 : 8.90 (111 values), 100 and 1000 iterations, seed 1
%                 (times DynIn on the dense sweep and gives continuation its natural setting)
% New cases: 6 values of r x 3 seeds x {classical, continuation} x {100, 300, 1000} iterations.
% Each case is saved to its own CSV as soon as it finishes; re-running the script skips finished cases.
% The grading against certified LIM values is done afterwards in Python (scripts/grade_dynin_cases.py).

clear; clc;
root = fullfile(userpath, 'glim_ferro');
cd(userpath);
if isfolder(root)
    warning('off', 'MATLAB:rmpath:DirNotFound'); rmpath(genpath(root)); rmdir(root, 's');
end
mkdir(root);

%% DynIn from GitHub
zipfile = fullfile(root, 'DynIn.zip');
% Use a manually downloaded copy if present (DynIn-main.zip next to this script or in the
% MATLAB user folder); otherwise download it from GitHub.
here = fileparts(mfilename('fullpath'));
manual = {fullfile(here, 'DynIn-main.zip'), fullfile(userpath, 'DynIn-main.zip')};
manual = manual(cellfun(@(f) isfile(f), manual));
if ~isempty(manual)
    copyfile(manual{1}, zipfile); fprintf('Using local DynIn copy: %s\n', manual{1});
else
    websave(zipfile, 'https://github.com/GlobalDynamicsRG/DynIn/archive/refs/heads/main.zip');
end
unzip(zipfile, root);
dynin = fullfile(root, 'DynIn-main', 'DynIn_v1.1.0', 'functions');
assert(isfile(fullfile(dynin, 'compute_LIM_FP.m')), 'DynIn download failed');
addpath(dynin);
work = fullfile(root, 'ferro'); mkdir(work);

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

%% Run
cd(work);
assert(startsWith(which('sys_solver'), work), 'wrong sys_solver on the path');
assert(startsWith(which('sistema'), work), 'wrong sistema on the path');
k2 = pi^2/2; M3 = 1.1;
mk = @(M1, r) struct('sigma', 10, 'b', 8/3, 'eps', 1, 'r', r, 'm', pi*k2*M1*M3 / (pi^2 + k2*(1+M1)*M3));
% equilibria must match the Python model (ferro/model.py) before anything runs
assert(norm(xe_convective(mk(20, 8.4)) - [6.1711 3.3923 7.8503]) < 1e-3, 'equilibrium mismatch (M1 = 20)');
assert(norm(xe_convective(mk(0, 24.1)) - [7.848567 7.848567 23.1]) < 1e-5, 'equilibrium mismatch (M1 = 0)');
assert(norm(xe_convective(mk(5, 10.213676)) - [6.397098 3.997161 9.588836]) < 1e-5, 'equilibrium mismatch (M1 = 5)');
assert(norm(xe_convective(mk(50, 7.663401)) - [5.981 3.17974 7.131761]) < 1e-5, 'equilibrium mismatch (M1 = 50)');

CASES = struct( ...
  'name',  {'M1_0_lorenz', 'M1_5', 'M1_50', 'M1_20_dense'}, ...
  'M1',    {0, 5, 50, 20}, ...
  'r',     {[24.10 24.20 24.30 24.40 24.50 24.60], ...
            [10.213676 10.435712 10.657749 10.768767 10.879785 10.990803], ...
            [7.663401 7.833699 8.003997 8.174294 8.259443 8.344592], ...
            round(7.80:0.01:8.90, 2)}, ...
  'iters', {[100 300 1000], [100 300 1000], [100 300 1000], [100 1000]}, ...
  'seeds', {1:3, 1:3, 1:3, 1});
RUN = {'M1_0_lorenz', 'M1_5', 'M1_50', 'M1_20_dense'};   % order of the runs; edit to run a subset

cfg.weight = [1 1 1];
cfg.box_fun = @(xe) [xe - 10, xe + 10];
cfg.tfinal = 2000;
cfg.tfinal_fun = @(par, xe) max(2000, 4*log(100) / decay_rate(par, xe));
cfg.tols = [1e-6 1e-6];
cfg.r_conv = 0.04;
cfg.dynin_opts = {'plot_results', 0, 'plot_results_final', 0, 'discr', 701, ...
    'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
    'type_x0', 2, 'automatic', 1};

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now'));
if ispc
    [~, cpu] = system('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"');
    [~, pw] = system('powershell -NoProfile -Command "(Get-CimInstance Win32_Battery).BatteryStatus"');
elseif ismac
    [~, cpu] = system('sysctl -n machdep.cpu.brand_string'); [~, pw] = system('pmset -g batt | head -1');
else
    [~, cpu] = system('lscpu | grep "Model name"'); pw = 'n/a';
end
info.cpu = strtrim(cpu); info.power = strtrim(pw);   % Windows BatteryStatus 2 = on mains power
[~, mem] = memory_gb(); info.ram_gb = mem;
disp(info)

results = fullfile(userpath, 'glim_dynin_results');   % outside root, so finished cases survive a re-run
if ~isfolder(results), mkdir(results); end
writetable(struct2table(info, 'AsArray', true), fullfile(results, ['hardware_info_' datestr(now, 'yyyymmdd_HHMMSS') '.csv']));

modes = {'classical', 'continuation'};
for c = 1:numel(RUN)
    C = CASES(strcmp({CASES.name}, RUN{c}));
    out = fullfile(results, ['dynin_' C.name '.csv']);
    if isfile(out), fprintf('\n%s already done (%s); skipping\n', C.name, out); continue, end
    fprintf('\n######## case %s: M1 = %g, %d values of r ########\n', C.name, C.M1, numel(C.r));
    t_case = tic; rows = [];
    for mi = 1:numel(modes)
        for it = C.iters
            for s = C.seeds
                rng(s);
                cfg.n_iter = it;
                fprintf('\n[%s, %s, %d iterations, seed %d]  (%.0f min so far in this case)\n', C.name, modes{mi}, it, s, toc(t_case) / 60);
                res = continue_LIM_FP(mk(C.M1, C.r(1)), 'r', C.r, @xe_convective, cfg, modes{mi});
                rows = [rows; repmat([C.M1, mi-1, it, s], numel(C.r), 1), res.pvals, res.LIM, res.time, res.p_crit]; %#ok<AGROW>
            end
        end
    end
    T = array2table(rows, 'VariableNames', {'M1','continuation','n_iter','seed','r','LIM','time_s','pA','pB','pC'});
    writetable(T, out);
    fprintf('\n%s done in %.1f min -> %s\n', C.name, toc(t_case) / 60, out);
    fprintf('%-13s %6s %14s\n', 'mode', 'iter', 's per value');
    for mi = 1:numel(modes)
        for it = C.iters
            sel = T.continuation == mi-1 & T.n_iter == it;
            fprintf('%-13s %6d %14.2f\n', modes{mi}, it, mean(T.time_s(sel)));
        end
    end
end
fprintf('\nAll requested cases done. Send the whole folder:\n  %s\n', results);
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

function [ok, gb] = memory_gb()
% Total RAM in GB (best effort; NaN if unavailable)
ok = false; gb = NaN;
try
    if ispc
        [~, m] = memory; gb = m.PhysicalMemory.Total / 2^30; ok = true;
    elseif ismac
        [~, s] = system('sysctl -n hw.memsize'); gb = str2double(s) / 2^30; ok = true;
    else
        [~, s] = system('grep MemTotal /proc/meminfo'); gb = sscanf(s, 'MemTotal: %f') / 2^20; ok = true;
    end
catch
end
end
