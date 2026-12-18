function [dJ, den] = ek_sherman_morrison(A, m0, w, i, j, delta)
%EK_SHERMAN_MORRISON Exact change of J = w'*R*m0 when K(i,j) -> K(i,j)+delta.
%   den = det(-A')/det(-A); the formula is valid while den > 0 (equivalently A' Hurwitz).
R = (-A) \ eye(size(A));
u = zeros(size(A,1),1); u(j) = u(j) + 1; u(i) = u(i) - 1;
den = 1 - delta * (R(i,:) * u);
if den <= 0, dJ = NaN; return; end
dJ = delta * (w(:).' * R * u) * (R(i,:) * m0(:)) / den;
end
