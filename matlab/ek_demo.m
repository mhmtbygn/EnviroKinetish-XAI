% Two-compartment purification paradox check (Theorem S14), mirrors tests in Python.
a = 0.7; b = 0.4; d1 = 0.3; d2 = 0.05;
K = [0 a; b 0]; d = [d1; d2];
A = ek_state_matrix(K, d);
[P, R, z] = ek_risk_potential(A, [ones(2,1) [1;0]], [0;1]);
S = ek_edge_sensitivity(A, [ones(2,1) [1;0]], [0;1], [2 1]);
fprintf('dT/db = %.6f (negative: total persistence falls)\n', S(1));
fprintf('dE/db = %.6f (positive: exposure in x rises)\n', S(2));
