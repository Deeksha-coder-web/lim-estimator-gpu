function xe = xe_convective(par)
% Convective equilibrium with A > 0 (see ferro/model.py: fixed_points).
% Solves (r - C)(sigma + q C) = sigma, q = eps*sigma*m/(pi r), for 0 < C < r.
q = par.eps * par.sigma * par.m / (pi * par.r);
if q == 0
    C = par.r - 1;
else
    C = roots([-q, q*par.r - par.sigma, par.sigma*(par.r - 1)]);
    C = real(C(abs(imag(C)) < 1e-12 & real(C) > 0 & real(C) < par.r));
    C = min(C);   % the branch connected to onset at r = 1
end
A = sqrt(par.b * C / (par.r - C));
xe = [A, (par.r - C) * A, C];
end
