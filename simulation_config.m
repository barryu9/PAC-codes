function cfg = simulation_config(filename)
%SIMULATION_CONFIG Fano simulation defaults with optional local overrides.
%   simulation_config() reads simulation.local.json next to this function.
%   simulation_config('') returns the public defaults on every machine.
%   simulation_config(filename) requires the specified JSON file to exist.
cfg = struct('N', 64, 'k', 32, 'snr_dB', 3, 'dsnr', 3.5, 'n_iter', 60000);
if nargin == 0
    filename = fullfile(fileparts(mfilename('fullpath')), 'simulation.local.json');
    if ~isfile(filename)
        return
    end
end
if isempty(filename)
    return
end

overrides = jsondecode(fileread(filename));
if ~isstruct(overrides) || ~isscalar(overrides)
    error('PAC:InvalidConfig', 'Expected one JSON object.');
end
fields = fieldnames(overrides);
for i = 1:numel(fields)
    key = fields{i};
    if ~isfield(cfg, key)
        error('PAC:UnknownOption', 'Unknown simulation setting: %s', key);
    end
    cfg.(key) = overrides.(key);
end

validateattributes(cfg.N, {'numeric'}, {'scalar','real','finite','integer','>=',8});
if 2^nextpow2(cfg.N) ~= cfg.N
    error('PAC:InvalidLength', 'N must be a power of two.');
end
validateattributes(cfg.k, {'numeric'}, {'scalar','real','finite','integer','positive','<=',cfg.N});
validateattributes(cfg.dsnr, {'numeric'}, {'scalar','real','finite'});
validateattributes(cfg.snr_dB, {'numeric'}, {'vector','nonempty','real','finite'});
validateattributes(cfg.n_iter, {'numeric'}, {'vector','nonempty','real','finite','integer','positive'});
cfg.snr_dB = cfg.snr_dB(:).';
cfg.n_iter = cfg.n_iter(:).';
if isscalar(cfg.n_iter)
    cfg.n_iter = repmat(cfg.n_iter, size(cfg.snr_dB));
elseif numel(cfg.n_iter) ~= numel(cfg.snr_dB)
    error('PAC:FrameCounts', 'Provide one frame count or one per SNR point.');
end
end
