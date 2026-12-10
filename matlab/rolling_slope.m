function [m, s, slope] = rolling_slope(y, w)
% ROLLING_SLOPE  NaN-aware trailing mean, std and OLS slope (units per hour) over w samples.
%   Single engine, 1-minute samples. Mirrors core/features.py:rolling_stats via prefix sums.
%   Octave-compatible. Time O(n), space O(n).
  y = y(:);
  n = numel(y);
  ok = ~isnan(y);
  yv = y; yv(~ok) = 0;
  t = (0:n-1)' .* ok;
  i = (1:n)';
  lo = max(i - w + 1, 1);
  cnt = wsum(double(ok), i, lo);
  sy = wsum(yv, i, lo);   sy2 = wsum(yv .^ 2, i, lo);
  st = wsum(t, i, lo);    st2 = wsum(t .^ 2, i, lo);   sty = wsum(t .* yv, i, lo);
  m = sy ./ cnt;
  v = max(sy2 ./ cnt - m .^ 2, 0) .* cnt ./ (cnt - 1);
  s = sqrt(v);
  denom = cnt .* st2 - st .^ 2;
  slope = (cnt .* sty - st .* sy) ./ denom * 60;
  slope(denom <= 0) = NaN;
  m(cnt == 0) = NaN;
  s(cnt < 2) = NaN;
  slope(cnt < 2) = NaN;
end

function r = wsum(v, i, lo)
  c = [0; cumsum(v)];
  r = c(i + 1) - c(lo);
end
