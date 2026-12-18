% Cross-language check: reads cases exported by python (crosscheck_cases.txt),
% recomputes with the MATLAB/Octave functions, writes crosscheck_octave.txt.
fid = fopen('crosscheck_cases.txt'); ncase = fscanf(fid, '%d', 1);
out = fopen('crosscheck_octave.txt', 'w');
for c = 1:ncase
  n = fscanf(fid, '%d', 1);
  K = reshape(fscanf(fid, '%f', n*n), n, n)';  d = fscanf(fid, '%f', n);
  m0 = fscanf(fid, '%f', n); W = reshape(fscanf(fid, '%f', 2*n), 2, n)';
  e = fscanf(fid, '%d', 2)'; delta = fscanf(fid, '%f', 1); nk = fscanf(fid, '%d', 1); keep = fscanf(fid, '%d', nk);
  A = ek_state_matrix(K, d);
  [P, R, z] = ek_risk_potential(A, W, m0);
  S = ek_edge_sensitivity(A, W, m0, e);
  [dJ, den] = ek_sherman_morrison(A, m0, W(:,2), e(1), e(2), delta);
  [Ared, mred, Wred, J0] = ek_rpkd_schur(A, m0, W, keep);
  Jred = (Wred' * ((-Ared) \ mred))' + J0;
  Plo = ek_robust_potential(0.8*K, 1.2*K, 0.8*d, 1.2*d, W(:,2), false);
  Phi = ek_robust_potential(0.8*K, 1.2*K, 0.8*d, 1.2*d, W(:,2), true);
  fprintf(out, '%.17g ', [P(:,1)' P(:,2)' z' S(:)' dJ den Jred Plo' Phi']); fprintf(out, '\n');
end
fclose(fid); fclose(out);
