function [H, Kint] = ek_memory_kernel(A, obs, t)
%EK_MEMORY_KERNEL H(t) = A_xy expm(A_yy t) A_yx and its integral A_xy (-A_yy)^{-1} A_yx.
n = size(A,1); hid = setdiff(1:n, obs);
Axy = A(obs, hid); Ayx = A(hid, obs); Ayy = A(hid, hid);
H = zeros(numel(obs), numel(obs), numel(t));
for k = 1:numel(t), H(:,:,k) = Axy * expm(Ayy * t(k)) * Ayx; end
Kint = Axy * ((-Ayy) \ Ayx);
end
