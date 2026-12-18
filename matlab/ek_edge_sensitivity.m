function S = ek_edge_sensitivity(A, W, m0, edges)
%EK_EDGE_SENSITIVITY dJ_l/dk_ij = (P(j,l) - P(i,l)) * z(i) for edges = [i j] rows.
[P, ~, z] = ek_risk_potential(A, W, m0);
S = zeros(size(edges,1), size(W,2));
for e = 1:size(edges,1)
    i = edges(e,1); j = edges(e,2);
    S(e,:) = (P(j,:) - P(i,:)) * z(i);
end
end
