function xprime = sistema(t, x, par)
% Forced Duffing oscillator with negative linear stiffness
% (Szabo & Habib 2026, eq. 1):  x'' + 2 zeta x' - x + x^3 = F cos(omega t)
xprime = [x(2);
          -2*par.zeta*x(2) + x(1) - x(1)^3 + par.F*cos(par.omega*t)];
end
