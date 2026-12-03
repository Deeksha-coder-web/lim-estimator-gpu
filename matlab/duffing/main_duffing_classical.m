% Phase 2: DynIn LIM of the stable in-well period-1 orbits (INR, IR) of the forced
% Duffing oscillator, zeta = 0.05, omega = 1.1 (Szabo & Habib 2026, Fig. 7b and
% the "no continuation" rows of Table 3). Orbit start points come from the Python
% shooting continuation (duffing_orbits.csv: F, branch 0=INR/1=IR, x0, v0).
%
% Settings follow the paper's Table 2: Nt = 30 phases, discr = 701, phase-space
% boundary [-5, 5] for all coordinates. tfinal = 300 (DynIn's default 1000 would
% preallocate ~2 GB at Nt = 30; the in-well orbits converge well within 300).
%
% Set QUICK = true first: one F value, one run, to measure the cost.

clear; clc;
QUICK = true;

here = fileparts(mfilename('fullpath'));
cd(here);
addpath(fullfile(here, '..', '..', 'external', 'DynIn', 'DynIn_v1.1.0', 'functions'));
which sys_solver_HEPO   % MUST be this folder's copy, not DynIn/functions
which sistema

par.zeta = 0.05; par.omega = 1.1; par.T = 2*pi/par.omega;
orbits = readmatrix('duffing_orbits.csv');   % F, branch, x0, v0

if QUICK
    orbits = orbits(orbits(:,1) == 0.1 & orbits(:,2) == 0, :);   % INR at F = 0.1
    iters = 100; seeds = 1;
else
    iters = [20 40 100];
    seeds = 1:3;      % the paper uses 10 repeats
end

info.matlab = version; info.arch = computer; info.cores = feature('numcores');
info.date = char(datetime('now')); disp(info)

rows = [];
for k = 1:size(orbits,1)
    par.F = orbits(k,1);
    xe0 = [orbits(k,3), orbits(k,4), 0];      % [x, v, t0]
    for it = iters
        for s = seeds
            rng(s);
            [LIM, OutL] = compute_LIM_HEPO(xe0, par, 'weight', [1 1], 'Nt', 30, ...
                'number_of_steps', it, 'discr', 701, 'spaceboundary', [-5 -5 5 5], ...
                'tfinal', 300, 'type_x0', 2, 'automatic', 1, 't0', 0, 'check_per', 1, ...
                'plot_results', 0, 'plot_results_final', 0);
            fprintf('F = %.3f %s, %3d iterations, seed %d: LIM = %.4f, time = %.1f s\n', ...
                par.F, ternary(orbits(k,2)==0,'INR','IR '), it, s, LIM, OutL.total_time);
            rows = [rows; par.F, orbits(k,2), it, s, LIM, OutL.total_time]; %#ok<AGROW>
        end
    end
end

out_dir = fullfile(here, '..', 'results');
if ~isfolder(out_dir), mkdir(out_dir); end
fname = ternary(QUICK, 'dynin_duffing_quick.csv', 'dynin_duffing_classical.csv');
writetable(array2table(rows, 'VariableNames', {'F','branch','n_iter','seed','LIM','time_s'}), ...
    fullfile(out_dir, fname));
disp(['Saved to matlab/results/' fname])

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
