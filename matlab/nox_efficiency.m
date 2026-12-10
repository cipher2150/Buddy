function eta = nox_efficiency(nox_in, nox_out, temp, min_temp)
% NOX_EFFICIENCY  eta = 1 - NOx_out ./ NOx_in, NaN where NOx_in <= 50 ppm or temp < min_temp.
%   Mirrors core/features.py:nox_efficiency. Octave-compatible. Time O(n), space O(n).
  if nargin < 4
    min_temp = 200;
  end
  eta = 1 - nox_out ./ nox_in;
  eta(~(nox_in > 50 & temp >= min_temp)) = NaN;
end
