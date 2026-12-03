function [conv, xt] = classify_trajectory(x0, xe, par, cfg, spaceboundary)
% Integrate one trajectory (ode45, same tolerances as DynIn) and decide whether
% it converges to the fixed point xe.
%   conv = true  : entered the ball of weighted radius cfg.r_conv around xe
%   conv = false : left the phase-space box (decided), or did not converge by
%                  cfg.tfinal (undecided; counts as non-converging, like DynIn
%                  'automatic',1)
% xt: points whose distance bounds the LIM. All trajectory samples for a decided
% escape; only x0 for an undecided trajectory, whose tail may still be converging
% (PHASE2_FINDINGS section 9).

dim = numel(xe);
lo = spaceboundary(1:dim); hi = spaceboundary(dim+1:2*dim);
if sqrt(sum(cfg.weight(:) .* (x0(:) - xe(:)).^2)) < cfg.r_conv   % already inside: the event would never fire
    conv = true; xt = x0(:)'; return
end
ev = @(t, x) events(x, xe, cfg.weight, cfg.r_conv, lo, hi);
opt = odeset('RelTol', cfg.tols(1), 'AbsTol', cfg.tols(2), 'Events', ev);
[~, xt, ~, ~, ie] = ode45(@(t, x) sistema(t, x, par), [0 cfg.tfinal], x0(:), opt);
conv = ~isempty(ie) && ie(end) == 1;
if isempty(ie)                % undecided
    xt = x0(:)';
end
end

function [value, isterminal, direction] = events(x, xe, w, r_conv, lo, hi)
d = sqrt(sum(w(:) .* (x(:) - xe(:)).^2));
value = [d - r_conv; min([x(:) - lo(:); hi(:) - x(:)])];
isterminal = [1; 1];
direction = [-1; -1];
end
