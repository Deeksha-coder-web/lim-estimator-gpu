function [t, x] = sys_solver_HEPO(t0, tend, x0, par, tols)
% Solver interface expected by DynIn's compute_LIM_HEPO for a smooth forced system.
% IMPORTANT: DynIn's functions/ folder ships a sys_solver_HEPO.m written for an
% impact (flight/stance) oscillator; this local file must shadow it.
option = odeset('RelTol', tols(1), 'AbsTol', tols(2));
[t, x] = ode45(@(tt, xt) sistema(tt, xt, par), [t0 tend], x0(:), option);
end
