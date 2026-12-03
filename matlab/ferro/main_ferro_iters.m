% Diagnostic 2 for DynIn's overestimate at ferro r = 7.8 (reference 3.433).
% Result of main_ferro_discr.m: identical LIM for discr = 701, 1401, 2801, so the
% cell grid is NOT the cause. Next suspects: too few iterations, and the short
% bisection (bis_iter_max = 5 halvings -> resolution ~R/32 ~ 0.1 here).

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
which sys_solver

par.sigma = 10; par.b = 8/3; par.eps = +1; par.r = 7.8;
k2 = pi^2/2; M1 = 20; M3 = 1.1;
par.m = pi*k2*M1*M3 / (pi^2 + k2*(1+M1)*M3);
xe0 = xe_convective(par);

settings = [100 5; 300 5; 1000 5; 100 15; 300 15; 1000 15];   % [number_of_steps, bis_iter_max]
seeds = 1:3;
rows = [];
for k = 1:size(settings,1)
    for s = seeds
        rng(s);
        [LIM, OutL] = compute_LIM_FP(xe0, par, 'weight', [1 1 1], ...
            'plot_results', 0, 'plot_results_final', 0, 'number_of_steps', settings(k,1), ...
            'bis_iter_max', settings(k,2), ...
            'spaceboundary', [xe0 - 10, xe0 + 10], 'discr', 701, 'tfinal', 2000, ...
            'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
            'type_x0', 2, 'check_equilibrium', 0, 'automatic', 1);
        fprintf('steps %4d, bis_iter_max %2d, seed %d: LIM = %.4f, time = %.1f s\n', ...
            settings(k,1), settings(k,2), s, LIM, OutL.total_time);
        rows = [rows; settings(k,:), s, LIM, OutL.total_time]; %#ok<AGROW>
    end
end
out_dir = fullfile(here, '..', 'results');
writetable(array2table(rows, 'VariableNames', {'n_steps','bis_iter_max','seed','LIM','time_s'}), ...
    fullfile(out_dir, 'dynin_ferro_iters.csv'));
disp('Saved to matlab/results/dynin_ferro_iters.csv')
