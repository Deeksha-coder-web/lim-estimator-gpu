% Phase 2: LIM of the convective state of the ferroconvection model (published
% sign, eps = +1; Laroze et al. 2013 parameters) across its coexistence window,
% classical DynIn vs the Szabo-Habib continuation. Same settings as Lorenz.

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
addpath(fullfile(here, '..', 'continuation'));
which sys_solver   % must be this folder's copy
which sistema      % must be this folder's copy

% P = 10, k = pi/sqrt(2), M1 = 20, M3 = 1.1:
par0.sigma = 10; par0.b = 8/3; par0.eps = +1; par0.r = 8.4;
k2 = pi^2/2; M1 = 20; M3 = 1.1;
par0.m = pi*k2*M1*M3 / (pi^2 + k2*(1+M1)*M3);      % M13 = 2.753587

% Cross-check against the Python model (ferro/model.py) before running:
xe_check = xe_convective(par0);
assert(norm(xe_check - [6.1711 3.3923 7.8503]) < 1e-3, 'equilibrium does not match the Python model');

r_vals = 7.8:0.1:8.9;   % coexistence window ~(7.8, 9.0); Hopf at 9.0065

cfg.weight = [1 1 1];
cfg.box_fun = @(xe) [xe - 10, xe + 10];   % C- (x = -A) stays outside the box
cfg.tfinal = 2000;
cfg.tols = [1e-6 1e-6];
cfg.r_conv = 0.04;
cfg.dynin_opts = {'plot_results', 0, 'plot_results_final', 0, 'discr', 701, ...
    'num_of_cell_around_equilibrium', 3, ...
    'rep_periodic', 1e9, 'rep_fix_point', 1e9, 'type_x0', 2, 'automatic', 1};

iters = [20 100];
seeds = 1:3;
modes = {'classical', 'continuation'};

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

results = struct([]);
for mi = 1:numel(modes)
    for it = iters
        for s = seeds
            rng(s);
            cfg.n_iter = it;
            fprintf('\n[%s, %d iterations, seed %d]\n', modes{mi}, it, s);
            res = continue_LIM_FP(par0, 'r', r_vals, @xe_convective, cfg, modes{mi});
            res.mode = modes{mi}; res.n_iter = it; res.seed = s;
            results = [results, res]; %#ok<AGROW>
        end
    end
end

out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
save(fullfile(out_dir, 'dynin_ferro_continuation.mat'), 'results', 'info', 'cfg', 'r_vals', 'par0');
rows = [];
for kk = 1:numel(results)
    mcode = double(strcmp(results(kk).mode, 'continuation'));
    rows = [rows; repmat([mcode, results(kk).n_iter, results(kk).seed], numel(r_vals), 1), ...
            results(kk).pvals, results(kk).LIM, results(kk).time]; %#ok<AGROW>
end
writetable(array2table(rows, 'VariableNames', {'continuation','n_iter','seed','r','LIM','time_s'}), ...
    fullfile(out_dir, 'dynin_ferro_continuation.csv'));
disp('Saved to matlab/results/.')
