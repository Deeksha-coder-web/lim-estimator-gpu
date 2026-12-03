function [conv, L] = classify_periodic(x0, J, S, par, cfg)
% Integrate from x0 at phase J (time (J-1) T/Nt) and decide whether the
% trajectory converges to the periodic orbit sampled by S (Nt x 2).
%   conv : distance to the orbit point of the same phase < cfg.conv_tol
%   L    : an upper bound on the LIM when conv is false:
%          - decided non-converging (distance no longer shrinking over a block of
%            length tfinal): smallest same-phase distance along the trajectory,
%            DynIn's periodic-orbit measure (every point of it fails to converge)
%          - still undecided after cfg.max_blocks blocks: the start distance only.
%            The closest approach of a trajectory that may still be converging is
%            NOT a bound (PHASE2_FINDINGS section 9).
if ~isfield(cfg, 'max_blocks'), cfg.max_blocks = 10; end
Nt = cfg.Nt; Ts = par.T / Nt;
K = ceil(cfg.tfinal / Ts);
opt = odeset('RelTol', cfg.tols(1), 'AbsTol', cfg.tols(2));
w = cfg.weight(:)';
x = x0(:); j0 = J - 1; dmin = inf; d_prev = inf;
L = sqrt(sum(w .* (x0(:)' - S(J,:)).^2));
for blk = 1:cfg.max_blocks
    t0 = j0 * Ts;
    [~, X] = ode45(@(t, y) sistema(t, y, par), t0 + (0:K) * Ts, x, opt);
    ph = mod(j0 + (0:size(X,1)-1)', Nt) + 1;
    d = sqrt(sum(w .* (X - S(ph,:)).^2, 2));
    dmin = min(dmin, min(d));
    if d(end) < cfg.conv_tol
        conv = true; return
    end
    if d(end) > 0.9 * d_prev            % no longer shrinking: settled elsewhere
        conv = false; L = dmin; return
    end
    d_prev = d(end); x = X(end,:)'; j0 = j0 + K;
end
conv = false;                            % undecided: start distance only
end
