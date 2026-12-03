function xprime = sistema(t,x,par)
    xprime = zeros(3,1);
    xprime(1) = par.sigma * (x(2) - x(1));
    xprime(2) = par.r * x(1) - x(2) - x(1) * x(3);
    xprime(3) = x(1) * x(2) - par.b * x(3);
end
