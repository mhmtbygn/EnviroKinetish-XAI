function [P, K, d] = ek_robust_potential(Klo, Khi, dlo, dhi, w, maximize)
% Exact componentwise sup (maximize=true) or inf of the risk potential over a
% rate box, by robust policy iteration (per-compartment rectangular box).
n = size(Klo, 1); w = w(:);
if maximize, K = Khi; d = dlo; else, K = Klo; d = dhi; end
for it = 1:200
  A = ek_state_matrix(K, d);
  P = max((-A') \ w, 0); tol = 1e-11 * max(max(P), realmin);
  Kn = K; dn = d;
  for i = 1:n
    lo = Klo(i,:)'; hi = Khi(i,:)'; x = lo;
    if maximize, di = dlo(i); else, di = dhi(i); end
    R = (w(i) + x' * P) / max(di + sum(x), realmin);
    for k = 1:(4*n+5)
      if maximize, xn = lo; xn(P > R + tol) = hi(P > R + tol); dn_i = dlo(i);
      else, xn = lo; xn(P < R - tol) = hi(P < R - tol); dn_i = dhi(i); end
      Rn = (w(i) + xn' * P) / max(dn_i + sum(xn), realmin);
      if isequal(xn, x) && dn_i == di, break; end
      x = xn; di = dn_i; R = Rn;
    end
    Kn(i,:) = x'; Kn(i,i) = 0; dn(i) = di;
  end
  if isequal(Kn, K) && isequal(dn, d), return; end
  K = Kn; d = dn;
end
end
