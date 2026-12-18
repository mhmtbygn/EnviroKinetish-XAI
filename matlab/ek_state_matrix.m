function A = ek_state_matrix(K, d)
%EK_STATE_MATRIX Metzler kinetic operator from transfer rates K(i,j) (i->j) and removal d.
%   A(j,i) = K(i,j) for j~=i;  A(i,i) = -(sum_j K(i,j) + d(i)).
%   Reference implementation mirroring envirokinetish.kinetics.state_matrix.
if any(K(:) < 0) || any(d(:) < 0), error('rates must be nonnegative'); end
if any(diag(K) ~= 0), error('self transfer must be zero'); end
A = K.';
A(1:size(A,1)+1:end) = -(sum(K, 2) + d(:));
end
