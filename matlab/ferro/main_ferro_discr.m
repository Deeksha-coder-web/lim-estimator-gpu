% Diagnostic: does DynIn's 6.5% overestimate at ferro r = 7.8 come from its cell grid?
%
% Python FP64 reference (300 rays, verified with DOP853 at rtol 1e-11): LIM = 3.433.
% DynIn (discr = 701, 100 iterations): 3.655 +- 0.027.
% Hypothesis: escaping trajectories that start near the basin boundary shadow the
% unstable periodic orbit through cells already marked "converging", and are
% labelled converging. If so, finer cells should move DynIn down towards 3.43.

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
which sys_solver
which sistema

par.sigma = 10; par.b = 8/3; par.eps = +1; par.r = 7.8;
k2 = pi^2/2; M1 = 20; M3 = 1.1;
par.m = pi*k2*M1*M3 / (pi^2 + k2*(1+M1)*M3);
xe0 = xe_convective(par);

discr_vals = [701 1401 2801];
seeds = 1:3;

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

rows = [];
for discr = discr_vals
    fprintf('\ndiscr = %d (cell width %.4f)\n', discr, 20/discr);
    for s = seeds
        rng(s);
        [LIM, OutL] = compute_LIM_FP(xe0, par, 'weight', [1 1 1], ...
            'plot_results', 0, 'plot_results_final', 0, 'number_of_steps', 100, ...
            'spaceboundary', [xe0 - 10, xe0 + 10], 'discr', discr, 'tfinal', 2000, ...
            'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
            'type_x0', 2, 'check_equilibrium', 0, 'automatic', 1);
        tipo = arrayfun(@(c) sum(OutL.tipo == c), 1:4);
        fprintf('  seed %d: LIM = %.4f, time = %.1f s, tipo [conv known out new] = %s\n', ...
            s, LIM, OutL.total_time, mat2str(tipo));
        rows = [rows; discr, s, LIM, OutL.total_time, tipo]; %#ok<AGROW>
    end
end

out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
writetable(array2table(rows, 'VariableNames', ...
    {'discr','seed','LIM','time_s','n_conv','n_known','n_out','n_new'}), ...
    fullfile(out_dir, 'dynin_ferro_discr.csv'));
disp('Saved to matlab/results/.')
