% Re-run of the points closest to the Hopf point (r_H = 24.737) with the
% integration horizon scaled to the decay rate of C+.
%
% Why: near the Hopf point C+ attracts only weakly (Re(lambda) = -0.0011 at
% r = 24.70), so converging trajectories need ~3000+ time units to settle. With
% the fixed tfinal = 2000 of main_lorenz_continuation.m they timed out, were
% counted as diverging, and r = 24.70 gave LIM = 0.06-0.3 instead of ~0.8.
%
% tfinal = max(2000, 4*ln(100)/|Re(lambda)|), the same rule as the Python reference.
% Expect each run to be slower than at r = 24.5 (minutes rather than seconds).

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
which sys_solver   % must be this folder's copy

par.sigma = 10; par.b = 8/3;
r_vals = [24.60 24.65 24.70];
seeds = 1:3;
number_of_steps = 100;
Ts = 0.1;          % sampling step (default 0.05); halves DynIn's preallocated memory at large tfinal

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

rows = [];
for r = r_vals
    par.r = r;
    a = sqrt(par.b*(r-1));
    xe0 = [a, a, r-1];
    J = [-par.sigma, par.sigma, 0; r - xe0(3), -1, -xe0(1); xe0(2), xe0(1), -par.b];
    decay = abs(max(real(eig(J))));
    tfinal = max(2000, 4*log(100)/decay);
    fprintf('\nr = %.2f: Re(lambda) = %.5f, tfinal = %.0f\n', r, -decay, tfinal);
    for s = seeds
        rng(s);
        [LIM, OutL] = compute_LIM_FP(xe0, par, 'weight', [1 1 1], ...
            'plot_results', 0, 'plot_results_final', 0, 'number_of_steps', number_of_steps, ...
            'spaceboundary', [xe0 - 10, xe0 + 10], 'discr', 701, 'tfinal', tfinal, 'Ts', Ts, ...
            'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
            'type_x0', 2, 'check_equilibrium', 0, 'automatic', 1);
        tipo = arrayfun(@(c) sum(OutL.tipo == c), 1:4);
        fprintf('  seed %d: LIM = %.4f, time = %.1f s, tipo [conv known out new] = %s\n', ...
            s, LIM, OutL.total_time, mat2str(tipo));
        rows = [rows; r, s, LIM, OutL.total_time, tfinal, tipo]; %#ok<AGROW>
    end
end

out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
writetable(array2table(rows, 'VariableNames', ...
    {'r','seed','LIM','time_s','tfinal','n_conv','n_known','n_out','n_new'}), ...
    fullfile(out_dir, 'dynin_lorenz_nearhopf.csv'));
save(fullfile(out_dir, 'dynin_lorenz_nearhopf.mat'), 'rows', 'info');
disp('Saved to matlab/results/.')
