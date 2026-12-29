function run_pac_tests()
%RUN_PAC_TESTS Regression checks for the classic MATLAB implementation.
% Run from the project root with addpath('tests'); run_pac_tests
root = fileparts(fileparts(mfilename('fullpath')));
saved_path = path;
restore_path = onCleanup(@() path(saved_path));
addpath(root, genpath(fullfile(root, 'Codes')));
assert(strcmpi(which('paccode'), fullfile(root, 'Codes', 'paccode.m')), ...
    'Another paccode implementation is on the MATLAB path.');
global operation_count_C operation_count_P
restore_counts = onCleanup(@() set_counts(operation_count_C, operation_count_P));
set_counts(0, 0);
g = [1 0 1 1 0 1 1];
stream = RandStream('mt19937ar', 'Seed', 25);

% The previous threshold selection could produce more than L survivors.
for N = [64 256 128]
    c = paccode(N, N/2, g, 0, 'GA', 3.5);
    u = randi(stream, [0 1], N/2, 1);
    x = c.encode(u);
    assert(isequal(size(x), [N 1]) && all(x == 0 | x == 1));
    signs = 1 - 2*x;
    equal = 10*signs;
    varied = (8 + 4*rand(stream, N, 1)).*signs;
    for L = [4 32]
        assert(isequal(c.SCL_decoder(equal, L), u));
        assert(isequal(c.SCL_decoder(varied, L), u));
    end
    assert(isequal(c.Fano_decoder(equal, zeros(1,N), 1), u));
    assert(isequal(c.Viterbi_decoder(equal, 4), u));
end
fprintf('PASS: 12 SCL and 6 Fano/list Viterbi round trips.\n');

% All branches tie. Keep the lower parent slot, then input 0 before 1.
c = paccode(32, 16, g, 0, 'RM');
for L = [1 3 4 7 32]
    assert(isequal(c.SCL_decoder(zeros(32,1), L), zeros(16,1)));
    llr = repmat([1; 0; -1; 0], 8, 1);
    first = c.SCL_decoder(llr, L);
    assert(isequal(c.SCL_decoder(llr, L), first));
end
fprintf('PASS: zero and quantized LLRs for five list sizes.\n');

% Compare a full list to an independent search over every encoded message.
check_full_list(paccode(8, 3, g, 0, 'RM'), 8, 40, stream);
fprintf('PASS: 40 exhaustive small-code comparisons.\n');
if ~isempty(which('comm.CRCGenerator')) && ~isempty(which('comm.CRCDetector'))
    % There are only 2^(4+4) paths. At L=512 the live slots have gaps.
    check_full_list(paccode(16, 4, g, 4, 'RM'), 512, 8, stream);
    fprintf('PASS: 8 CRC-aided comparisons with noncontiguous slots.\n');
else
    fprintf('SKIP: CRC checks require comm.CRCGenerator and comm.CRCDetector.\n');
end

c = paccode(128, 64, g, 0, 'RM-Polar', 3);
u = randi(stream, [0 1], 64, 1);
llr = 10*(1 - 2*c.encode(u));
assert(isequal(c.Fano_decoder(llr, c.get_PE_GA(4), 1), u));
fprintf('PASS: RM-Polar construction and GA-based Fano bias.\n');
check_configuration();
fprintf('PASS: simulation defaults, local overrides and input validation.\n');
end

function check_full_list(c, L, frames, stream)
k = c.information_length;
messages = dec2bin(0:2^k-1, k) - '0';
words = zeros(c.code_length, size(messages,1));
for i = 1:size(messages,1)
    words(:,i) = c.encode(messages(i,:).');
end
assert(size(unique(words.', 'rows'), 1) == size(messages,1));
for i = 1:frames
    llr = randn(stream, c.code_length, 1);
    [~, index] = max(llr.' * (1 - 2*words));
    assert(isequal(c.SCL_decoder(llr, L), messages(index,:).'));
end
end

function check_configuration()
defaults = simulation_config('');
assert(defaults.N == 64 && defaults.k == 32 && defaults.n_iter == 60000);
file = [tempname, '.json'];
write_json(file, struct('N', 128, 'k', 64, 'snr_dB', [1 2], 'n_iter', 3));
cleanup = onCleanup(@() delete(file));
cfg = simulation_config(file);
assert(cfg.N == 128 && cfg.k == 64 && cfg.dsnr == defaults.dsnr);
assert(isequal(cfg.snr_dB, [1 2]) && isequal(cfg.n_iter, [3 3]));
check_rejected(file, struct('N', 48), 'PAC:InvalidLength');
check_rejected(file, struct('n_iter', [1 2]), 'PAC:FrameCounts');
check_rejected(file, struct('unknown', 1), 'PAC:UnknownOption');
end

function check_rejected(file, cfg, id)
write_json(file, cfg);
try
    simulation_config(file);
catch err
    assert(strcmp(err.identifier, id), 'Unexpected error: %s', err.message);
    return
end
error('PAC:TestFailed', 'Expected error %s.', id);
end

function write_json(file, cfg)
fid = fopen(file, 'wt');
assert(fid >= 0, 'Cannot create test configuration.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', jsonencode(cfg));
end

function set_counts(c, p)
global operation_count_C operation_count_P
operation_count_C = c;
operation_count_P = p;
end
