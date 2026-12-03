%% run_phase2_checks.m  -- self-contained Phase 2 checks (GPU-LIM project)
% Paste into a NEW script in MATLAB Online, save it, press Run.
% It (1) downloads DynIn v1.1.0 from GitHub into a fresh folder,
%    (2) writes the system files for the ferroconvection model and the forced
%        Duffing oscillator, (3) runs the two pending tests, (4) saves CSVs.
% Everything goes into <userpath>/glim_phase2 (deleted and recreated on each run).

clear; clc;
root = fullfile(userpath, 'glim_phase2');      % userpath = /MATLAB Drive in MATLAB Online
cd(userpath);                                   % never sit inside the folder being deleted
if isfolder(root)
    warning('off', 'MATLAB:rmpath:DirNotFound'); rmpath(genpath(root)); rmdir(root, 's');
end
mkdir(root);

%% 1. DynIn from GitHub -----------------------------------------------------
zipfile = fullfile(root, 'DynIn.zip');
websave(zipfile, 'https://github.com/GlobalDynamicsRG/DynIn/archive/refs/heads/main.zip');
unzip(zipfile, root);
dynin = fullfile(root, 'DynIn-main', 'DynIn_v1.1.0', 'functions');
assert(isfile(fullfile(dynin, 'compute_LIM_FP.m')), 'DynIn download failed');
addpath(dynin);           % we cd into each system folder, so its local files take precedence
results = fullfile(root, 'results'); mkdir(results);

%% 2. System files -----------------------------------------------------------
ferro = fullfile(root, 'ferro');  mkdir(ferro);
write_file(fullfile(ferro, 'sistema.m'), {
 'function xprime = sistema(t, x, par)'
 '% Generalized Lorenz ferroconvection model, published sign (eps = +1)'
 'Q = par.eps * par.sigma * par.m / (pi * par.r);'
 'xprime = [par.sigma*(x(2)-x(1)) + Q*x(2)*x(3); par.r*x(1) - x(2) - x(1)*x(3); x(1)*x(2) - par.b*x(3)];'
 'end'});
write_file(fullfile(ferro, 'sys_solver.m'), {
 'function x = sys_solver(Ts, x0, par, tols)'
 'option = odeset(''RelTol'', tols(1), ''AbsTol'', tols(2));'
 '[~, x] = ode45(@(t, xt) sistema(t, xt, par), [0 Ts], x0, option);'
 'end'});

duff = fullfile(root, 'duffing');  mkdir(duff);
write_file(fullfile(duff, 'sistema.m'), {
 'function xprime = sistema(t, x, par)'
 '% Forced Duffing oscillator, negative linear stiffness (Szabo & Habib 2026, eq. 1)'
 'xprime = [x(2); -2*par.zeta*x(2) + x(1) - x(1)^3 + par.F*cos(par.omega*t)];'
 'end'});
write_file(fullfile(duff, 'sys_solver_HEPO.m'), {
 'function [t, x] = sys_solver_HEPO(t0, tend, x0, par, tols)'
 '% Shadows the sys_solver_HEPO.m shipped in DynIn/functions (written for an impact oscillator).'
 'option = odeset(''RelTol'', tols(1), ''AbsTol'', tols(2));'
 '[t, x] = ode45(@(tt, xt) sistema(tt, xt, par), [t0 tend], x0(:), option);'
 'end'});

%% 3a. Test 1 -- ferroconvection r = 7.8: iterations and bisection depth ---------
% Python FP64 reference LIM = 3.433. DynIn (100 iterations) gave 3.62-3.68, and a
% finer cell grid changed nothing. Do more iterations or a deeper bisection help?
cd(ferro);
fprintf('\n=== Test 1: ferroconvection r = 7.8 ===\n');
fprintf('sys_solver used: %s\n', which('sys_solver'));
assert(startsWith(which('sys_solver'), ferro), 'wrong sys_solver on the path');
par = struct('sigma', 10, 'b', 8/3, 'eps', 1, 'r', 7.8);
k2 = pi^2/2; M1 = 20; M3 = 1.1;
par.m = pi*k2*M1*M3 / (pi^2 + k2*(1+M1)*M3);
xe0 = xe_convective(par);
fprintf('equilibrium [%.4f %.4f %.4f] (Python: 5.9225 3.2639 7.2489)\n', xe0);
settings = [100 5; 300 5; 1000 5; 100 15; 300 15; 1000 15];   % [iterations, bis_iter_max]
rows = [];
for k = 1:size(settings,1)
    for s = 1:3
        rng(s);
        [LIM, OutL] = compute_LIM_FP(xe0, par, 'weight', [1 1 1], 'plot_results', 0, ...
            'plot_results_final', 0, 'number_of_steps', settings(k,1), 'bis_iter_max', settings(k,2), ...
            'spaceboundary', [xe0 - 10, xe0 + 10], 'discr', 701, 'tfinal', 2000, ...
            'num_of_cell_around_equilibrium', 3, 'rep_periodic', 1e9, 'rep_fix_point', 1e9, ...
            'type_x0', 2, 'check_equilibrium', 0, 'automatic', 1);
        fprintf('  iterations %4d, bis_iter_max %2d, seed %d: LIM = %.4f (%.1f s)\n', ...
            settings(k,1), settings(k,2), s, LIM, OutL.total_time);
        rows = [rows; settings(k,:), s, LIM, OutL.total_time]; %#ok<AGROW>
    end
end
writetable(array2table(rows, 'VariableNames', {'n_steps','bis_iter_max','seed','LIM','time_s'}), ...
    fullfile(results, 'dynin_ferro_iters.csv'));

%% 3b. Test 2 -- forced Duffing, one run to check the setup and measure cost -----
% zeta = 0.05, omega = 1.1, F = 0.1, in-well non-resonant orbit (from Python shooting).
cd(duff);
fprintf('\n=== Test 2: forced Duffing, F = 0.1 (INR orbit) ===\n');
fprintf('sys_solver_HEPO used: %s\n', which('sys_solver_HEPO'));
assert(startsWith(which('sys_solver_HEPO'), duff), 'wrong sys_solver_HEPO on the path');
orbits = [  % F, branch (0 = INR, 1 = IR), x0, v0 at phase 0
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
writematrix(orbits, fullfile(duff, 'duffing_orbits.csv'));
dpar = struct('zeta', 0.05, 'omega', 1.1); dpar.T = 2*pi/dpar.omega;
row = orbits(abs(orbits(:,1) - 0.1) < 1e-9 & orbits(:,2) == 0, :);
dpar.F = row(1);
rng(1);
[LIM, OutL] = compute_LIM_HEPO([row(3), row(4), 0], dpar, 'weight', [1 1], 'Nt', 30, ...
    'number_of_steps', 100, 'discr', 701, 'spaceboundary', [-5 -5 5 5], 'tfinal', 300, ...
    'type_x0', 2, 'automatic', 1, 't0', 0, 'check_per', 1, 'plot_results', 0, 'plot_results_final', 0);
fprintf('  Duffing INR, F = 0.1: LIM = %.4f (%.1f s)\n', LIM, OutL.total_time);
writematrix([dpar.F, 0, 100, 1, LIM, OutL.total_time], fullfile(results, 'dynin_duffing_quick.csv'));

fprintf('\nDone. Results are in %s\n', results);
cd(root);

%% local functions ------------------------------------------------------------
function write_file(fname, lines)
fid = fopen(fname, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end

function xe = xe_convective(par)
% Convective equilibrium with A > 0: (r - C)(sigma + q C) = sigma, 0 < C < r.
q = par.eps * par.sigma * par.m / (pi * par.r);
C = roots([-q, q*par.r - par.sigma, par.sigma*(par.r - 1)]);
C = min(real(C(abs(imag(C)) < 1e-12 & real(C) > 0 & real(C) < par.r)));
A = sqrt(par.b * C / (par.r - C));
xe = [A, (par.r - C)*A, C];
end
