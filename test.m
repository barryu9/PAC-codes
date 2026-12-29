% Short, reproducible Fano example with RM-Polar construction.
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'Codes')));
stream = RandStream('mt19937ar', 'Seed', 2023);
N = 128;
k = 64;
g = [1 0 1 1 0 1 1];
pac = paccode(N, k, g, 0, 'RM-Polar', 3);
pe = pac.get_PE_GA(4);
snr_dB = 1.5;
sigma = 10^(-snr_dB/20) / sqrt(2 * pac.rate);
frames = 8;
frame_errors = 0;
for i = 1:frames
    u = randi(stream, [0 1], k, 1);
    x = pac.encode(u);
    y = 1 - 2*x + sigma * randn(stream, N, 1);
    llr = 2*y / sigma^2;
    d = pac.Fano_decoder(llr, pe, 1);
    frame_errors = frame_errors + ~isequal(u, d(:));
end
fprintf('Fano, N=%d K=%d, %.1f dB: %d frame errors in %d frames.\n', ...
    N, k, snr_dB, frame_errors, frames);
