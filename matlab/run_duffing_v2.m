%% run_duffing_v2.m -- Szabo & Habib (2026) forced-Duffing test, their protocol (Table 3)
% Re-run of run_duffing.m with (1) the fixed phase-I classifier (PHASE2_FINDINGS section 9),
% (2) the paper's protocol: 20, 40 and 100 iterations, 10 repeats, classical vs continuation,
% (3) DynIn's critical point saved for every value (validity check in Python), and
% (4) checkpointing: results are appended after every sweep and a re-run skips finished sweeps,
%     so the script can be stopped and restarted (or split across sessions).
% Self-contained: downloads DynIn, patches its periodic-orbit routine for continuation,
% writes all files, runs, and saves a CSV. Forced Duffing x'' + 2 zeta x' - x + x^3 = F cos(omega t),
% zeta = 0.05, omega = 1.1; LIM of the stable in-well orbits INR and IR along F
% (paper Fig. 7b, Table 3). Orbit start points come from our Python shooting continuation.
% Settings as the paper's Table 2: Nt = 30, discr = 701, boundary [-5, 5]; tfinal = 300.
%
% Runtime (estimate from the first run): per seed ~35 min (both modes, 20/40/100 iterations), so
% 10 seeds ~6 h. Seeds run in order 1, 2, ..., so stopping early still leaves complete seeds.
% To try it quickly first, set QUICK = true (2 F values per branch, seed 1 only; separate CSV).

clear; clc;
QUICK = false;

root = fullfile(userpath, 'glim_duffing');
cd(userpath);
if isfolder(root)
    warning('off', 'MATLAB:rmpath:DirNotFound'); rmpath(genpath(root)); rmdir(root, 's');
end
mkdir(root);

%% DynIn from GitHub
zipfile = fullfile(root, 'DynIn.zip');
websave(zipfile, 'https://github.com/GlobalDynamicsRG/DynIn/archive/refs/heads/main.zip');
unzip(zipfile, root);
dynin = fullfile(root, 'DynIn-main', 'DynIn_v1.1.0', 'functions');
assert(isfile(fullfile(dynin, 'compute_LIM_HEPO.m')), 'DynIn download failed');
addpath(dynin);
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
 'res.L0 = nan(n,1); res.Lpr = nan(n,1); res.phase = nan(n,1); res.pc = nan(n,3);'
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
 '    res.phase(i) = J_crit; res.pc(i,:) = pc(1:3);   % [x v t] of the DynIn critical point'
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

%% Run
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
cfg.tfinal = 300; cfg.tols = [1e-8 1e-8];            % DynIn's HEPO defaults
cfg.conv_tol = 1e-3;
cfg.dynin_opts = {'discr', 701, 'type_x0', 2, 'automatic', 1, 't0', 0, 'check_per', 1, ...
    'plot_results', 0, 'plot_results_final', 0};

iters = [20 40 100];
seeds = 1:10;
modes = {'classical', 'continuation'};
if QUICK, seeds = 1; end
info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)
[~, cpu] = system('lscpu | grep "Model name" || sysctl -n machdep.cpu.brand_string || wmic cpu get name'); disp(strtrim(cpu))

% results live outside root (root is wiped at the start of every run)
results = fullfile(userpath, 'glim_duffing_results'); if ~isfolder(results), mkdir(results); end
out_csv = fullfile(results, ternary(QUICK, 'dynin_duffing_v2_quick.csv', 'dynin_duffing_v2.csv'));
vars = {'branch','continuation','n_iter','seed','F','LIM','time_s','px','pv','pt','phase'};
done = zeros(0, 4);
if isfile(out_csv)
    Td = readtable(out_csv);
    done = unique(Td{:, {'branch','continuation','n_iter','seed'}}, 'rows');
    fprintf('Resuming: %d sweeps already in %s\n', size(done, 1), out_csv);
end

t_all = tic;
for s = seeds
    for branch = [0 1]
        Fv = ORB(ORB(:,2) == branch, 1)';
        if QUICK, Fv = Fv(1:2); end
        par0.branch = branch;
        for mi = 1:numel(modes)
            for it = iters
                if ismember([branch, mi-1, it, s], done, 'rows'), continue, end
                rng(s);
                cfg.n_iter = it;
                fprintf('\n[%s, %s, %d iterations, seed %d]  (%.0f min so far)\n', ternary(branch==0,'INR','IR'), ...
                    modes{mi}, it, s, toc(t_all) / 60);
                res = continue_LIM_HEPO(par0, 'F', Fv, orbit_fun, cfg, modes{mi});
                rows = [repmat([branch, mi-1, it, s], numel(Fv), 1), res.pvals, res.LIM, res.time, res.pc, res.phase];
                Tb = array2table(rows, 'VariableNames', vars);
                if isfile(out_csv), writetable(Tb, out_csv, 'WriteMode', 'append'); else, writetable(Tb, out_csv); end
            end
        end
    end
end
Tb = readtable(out_csv);

fprintf('\n===== Summary: mean time per parameter set and mean LIM =====\n');
fprintf('%-4s %-13s %5s %8s %12s %10s\n', 'orb', 'mode', 'iter', 'seeds', 'time/set s', 'mean LIM');
for branch = [0 1]
    for mi = 1:numel(modes)
        for it = iters
            sel = Tb.branch == branch & Tb.continuation == mi-1 & Tb.n_iter == it;
            fprintf('%-4s %-13s %5d %8d %12.2f %10.4f\n', ternary(branch==0,'INR','IR'), modes{mi}, it, ...
                numel(unique(Tb.seed(sel))), mean(Tb.time_s(sel)), mean(Tb.LIM(sel)));
        end
    end
end
fprintf('\nSaved %s\nPlease send that CSV (and this output: it records MATLAB version and CPU).\n', out_csv);
cd(userpath);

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

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
