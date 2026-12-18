function [Ared, mred, Wred, J0] = ek_rpkd_schur(A, m0, W, keep)
% Exact Risk-Preserving Kinetic Distillation (Schur complement), 1-based indices.
n = size(A, 1); S = sort(keep(:)); E = setdiff((1:n)', S);
ASS = A(S,S); ASE = A(S,E); AES = A(E,S); AEE = A(E,E);
X = (-AEE) \ AES; y = (-AEE) \ m0(E); Y = (-AEE') \ W(E,:);
Ared = ASS + ASE * X;
mred = m0(S) + ASE * y;
Wred = W(S,:) + AES' * Y;
J0 = (W(E,:)' * y)';
end
