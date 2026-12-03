% Phase 2: LIM of Lorenz C+ across the coexistence window, classical DynIn vs
% the Szabo-Habib predictor-corrector continuation (cf. their Table 3).
% Run main_lorenz.m first: it checks the setup and gives the cost of one run.

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
addpath(fullfile(here, '..', 'continuation'));
which sys_solver   % must be this folder's copy

par0.sigma = 10; par0.b = 8/3; par0.r = 24.5;
xe_fun = @(par) [sqrt(par.b*(par.r-1)), sqrt(par.b*(par.r-1)), par.r-1];
r_vals = 24.10:0.05:24.70;          % window 24.06 < r < 24.74, approaching the Hopf point

cfg.weight = [1 1 1];
cfg.box_fun = @(xe) [xe - 10, xe + 10];    % same box as main_lorenz.m
cfg.tfinal = 2000;
cfg.tols = [1e-6 1e-6];                    % DynIn defaults
cfg.r_conv = 0.04;                          % ~ the 3x3x3 converging block of DynIn
cfg.dynin_opts = {'plot_results', 0, 'plot_results_final', 0, 'discr', 701, ...
    'num_of_cell_around_equilibrium', 3, ...
    'rep_periodic', 1e9, 'rep_fix_point', 1e9, 'type_x0', 2, 'automatic', 1};

iters = [20 100];          % paper compares 20, 40 and 100
seeds = 1:3;               % paper uses 10 repeats; raise once the cost is known
modes = {'classical', 'continuation'};

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

results = struct([]);
for m = 1:numel(modes)
    for it = iters
        for s = seeds
            rng(s);
            cfg.n_iter = it;
            fprintf('\n[%s, %d iterations, seed %d]\n', modes{m}, it, s);
            res = continue_LIM_FP(par0, 'r', r_vals, xe_fun, cfg, modes{m});
            res.mode = modes{m}; res.n_iter = it; res.seed = s;
            results = [results, res]; %#ok<AGROW>
        end
    end
end

out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
save(fullfile(out_dir, 'dynin_lorenz_continuation.mat'), 'results', 'info', 'cfg', 'r_vals');

% Flat CSV: mode, n_iter, seed, r, LIM, time
rows = [];
for k = 1:numel(results)
    mcode = double(strcmp(results(k).mode, 'continuation'));
    rows = [rows; repmat([mcode, results(k).n_iter, results(k).seed], numel(r_vals), 1), ...
            results(k).pvals, results(k).LIM, results(k).time]; %#ok<AGROW>
end
writetable(array2table(rows, 'VariableNames', {'continuation','n_iter','seed','r','LIM','time_s'}), ...
    fullfile(out_dir, 'dynin_lorenz_continuation.csv'));
disp('Saved to matlab/results/.')
