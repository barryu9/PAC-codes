% Short, reproducible list Viterbi example with GA construction.
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'Codes')));
stream = RandStream('mt19937ar', 'Seed', 2023);
N = 128;
k = 64;
g = [1 0 1 1 0 1 1];
pac = paccode(N, k, g, 0, 'GA', 2);
snr_dB = 1;
sigma = 10^(-snr_dB/20) / sqrt(2 * pac.rate);
L = 4;
frames = 8;
frame_errors = 0;
for i = 1:frames
    u = randi(stream, [0 1], k, 1);
    x = pac.encode(u);
    y = 1 - 2*x + sigma * randn(stream, N, 1);
    llr = 2*y / sigma^2;
    d = pac.Viterbi_decoder(llr, L);
    frame_errors = frame_errors + ~isequal(u, d(:));
end
fprintf('List Viterbi, N=%d K=%d L=%d, %.1f dB: %d frame errors in %d frames.\n', ...
    N, k, L, snr_dB, frame_errors, frames);

