% CHECK_PARITY  Compare MATLAB/Octave outputs with Python on sample_small.csv. Errors on mismatch.
d = dlmread('sample_small.csv', ',', 1, 0);          % NOx_in, NOx_out, T
ref = dlmread('python_reference.csv', ',', 1, 0);    % eta, mean, std, slope
eta = nox_efficiency(d(:, 1), d(:, 2), d(:, 3));
[m, s, sl] = rolling_slope(eta, 60);
names = {'eta', 'eta_mean_1h', 'eta_std_1h', 'eta_slope_1h'};
got = [eta, m, s, sl];
for k = 1:4
  a = got(:, k); b = ref(:, k);
  assert(isequal(isnan(a), isnan(b)), [names{k} ': NaN pattern differs']);
  err = max(abs(a(~isnan(a)) - b(~isnan(b))));
  fprintf('%-14s max |diff| = %.3e\n', names{k}, err);
  assert(err < 1e-9, [names{k} ': mismatch']);
end
disp('PARITY OK');
