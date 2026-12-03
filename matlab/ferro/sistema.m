function xprime = sistema(t, x, par)
% Generalized Lorenz model for ferroconvection (Laroze et al. 2013, eqs. 16-18;
% Jayalatha et al. 2026, eqs. 26-28), canonical form of ferro/model.py:
%   A' = sigma (B - A) + eps Q B C,   Q = sigma m / (pi r)
%   B' = r A - B - A C
%   C' = A B - b C
% par: sigma, r, b, m (= M13), eps (+1 published, -1 re-derived).
Q = par.eps * par.sigma * par.m / (pi * par.r);
xprime = [par.sigma * (x(2) - x(1)) + Q * x(2) * x(3);
          par.r * x(1) - x(2) - x(1) * x(3);
          x(1) * x(2) - par.b * x(3)];
end
