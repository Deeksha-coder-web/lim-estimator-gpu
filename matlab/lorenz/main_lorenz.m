% DynIn baseline: LIM of the Lorenz convective fixed point C+ (sigma=10, b=8/3)
% in the coexistence window (C+ linearly stable, chaotic attractor present).
%
% Phase 2 baseline run for the GPU-LIM project. Corrected from the original
% DynIn_Lorenz_Prototype; see matlab/README.md for why each setting changed.
%
% Python brute-force reference (ferro/lim_reference.py, FP64, isotropic norm):
%   r = 24.5  ->  LIM_ref ~ 2.0 (see matlab/README.md for the exact value).
%   DynIn is an upper bound, so it should land at or slightly above this.

clear; clc;

% ---- paths ---------------------------------------------------------------
% Run this script from its own folder so the local sistema.m / sys_solver.m
% take precedence over DynIn's generic functions/sys_solver.m.
here = fileparts(mfilename('fullpath'));
cd(here);
% Path to DynIn's functions folder. Adjust if your copy lives elsewhere.
dynin_functions = fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions');
if ~isfolder(dynin_functions)
    error('DynIn functions folder not found at %s. Edit dynin_functions above.', dynin_functions);
end
addpath(dynin_functions);
which sys_solver   % must print the path of THIS folder, not DynIn/functions

% ---- system --------------------------------------------------------------
par.sigma = 10;
par.b     = 8/3;
par.r     = 24.5;          % window is 24.06 < r < 24.74

% C+ is known analytically, so DynIn's equilibrium search is switched off.
xe0 = [sqrt(par.b*(par.r-1)), sqrt(par.b*(par.r-1)), par.r-1];

% Isotropic distance (Gate G2 will fix the final norm; Phase 3 must use the same).
weight = [1 1 1];

% ---- DynIn settings ------------------------------------------------------
% Tight box around C+: every non-converging trajectory (to C- or the chaotic
% attractor) leaves it quickly and is classified as diverging (tipo 3).
% C- = -C+ in (x,y) lies outside (x = -7.9 < xe(1)-10). Half-width 10 is ~5x the
% LIM, so converging trajectories near the basin boundary stay inside.
half_width    = 10;
spaceboundary = [xe0 - half_width, xe0 + half_width];

% Cells: width 20/701 = 0.029. num_of_cell_around_equilibrium = 3 pre-marks a
% 3x3x3 block (+-1 cell, ~0.04) around C+ as converging: well inside the LIM.
% (With the original box +-30 and discr=101 the block reached ~0.9.)
discr = 701;
num_of_cell_around_equilibrium = 3;

% Near the Hopf point C+ is only weakly attracting (Re(lambda) = -0.0072 at
% r = 24.5): converging trajectories spiral in over ~500 loops and revisit the
% same cells many times. DynIn's default new-periodic-orbit test (10 revisits)
% would then mislabel them as diverging. All other attractors are outside the
% box, so the new-solution tests are disabled by large thresholds.
rep_periodic  = 1e9;
rep_fix_point = 1e9;
tfinal        = 2000;      % decay from ~2 to the converging block takes ~600 time units

number_of_steps = 100;     % Szabo & Habib (2026), Table 2
type_x0         = 2;       % bisection towards the basin boundary
n_repeats       = 10;      % DynIn is randomised; the paper averages 10 runs

% ---- environment record (for the timing table) ---------------------------
info.matlab = version;
info.arch   = computer;
info.cores  = feature('numcores');
info.date   = char(datetime('now'));
disp(info)

% ---- runs ----------------------------------------------------------------
LIM  = zeros(n_repeats,1);
T    = zeros(n_repeats,1);
Rhist = nan(number_of_steps+1, n_repeats);
tipo_counts = zeros(n_repeats,4);
for k = 1:n_repeats
    rng(k);   % reproducible random initial conditions
    [LIM(k), OutL] = compute_LIM_FP(xe0, par, 'weight', weight, ...
        'plot_results', 0, 'plot_results_final', 0, ...
        'number_of_steps', number_of_steps, 'spaceboundary', spaceboundary, ...
        'discr', discr, 'tfinal', tfinal, ...
        'num_of_cell_around_equilibrium', num_of_cell_around_equilibrium, ...
        'rep_periodic', rep_periodic, 'rep_fix_point', rep_fix_point, ...
        'type_x0', type_x0, 'check_equilibrium', 0, 'automatic', 1);
    T(k) = OutL.total_time;
    Rhist(:,k) = OutL.R;
    for c = 1:4, tipo_counts(k,c) = sum(OutL.tipo == c); end
    fprintf('run %2d: LIM = %.4f, time = %.1f s, tipo counts [conv known out new] = %s\n', ...
        k, LIM(k), T(k), mat2str(tipo_counts(k,:)));
end

fprintf('\nLorenz r = %.2f: LIM = %.4f +- %.4f (mean +- std over %d runs), min %.4f\n', ...
    par.r, mean(LIM), std(LIM), n_repeats, min(LIM));
fprintf('Python reference: ~2.0 (see README). Mean time per run: %.1f s\n', mean(T));

% ---- save for comparison with the Python reference -----------------------
out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
save(fullfile(out_dir, sprintf('dynin_lorenz_r%.2f.mat', par.r)), ...
    'LIM', 'T', 'Rhist', 'tipo_counts', 'info', 'par', 'xe0', 'weight', ...
    'spaceboundary', 'discr', 'tfinal', 'number_of_steps', 'type_x0');
writematrix([(1:n_repeats)', LIM, T, tipo_counts], ...
    fullfile(out_dir, sprintf('dynin_lorenz_r%.2f.csv', par.r)));
disp('Saved to matlab/results/.')
