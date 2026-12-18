function [P, R, z] = ek_risk_potential(A, W, m0)
%EK_RISK_POTENTIAL Resolvent R = (-A)^{-1}, potential P = R' * W, cumulative mass z = R*m0.
R = (-A) \ eye(size(A));
P = R.' * W;
if nargin > 2, z = R * m0(:); else, z = []; end
end
