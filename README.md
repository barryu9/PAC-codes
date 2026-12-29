# PAC-codes

**English** · [简体中文](README.zh-CN.md) · [Classic reference v1.0.0](https://github.com/barryu9/PAC-codes/tree/v1.0.0)

A MATLAB reference implementation of polarization-adjusted convolutional (PAC) codes. Use the same [`paccode` class](Codes/paccode.m) to construct a code, encode a message and compare successive cancellation list (SCL), Fano and list Viterbi decoding. The repository also includes CRC-aided SCL and [finite-blocklength bounds](PPV%20Bound).

For the later modular implementation, see [PAC-Codes-Matlab](https://github.com/barryu9/PAC-Codes-Matlab). This classic version keeps the original class interface, list Viterbi implementation and nine [historical result files](results). Run each project on its own MATLAB path to avoid picking up a helper from the other project.

## Decode one frame

The examples were tested in MATLAB R2025a. Start in this repository's root. GA and RM-Polar construction use `bitrevorder` from Signal Processing Toolbox. CRC-aided decoding also uses `comm.CRCGenerator` and `comm.CRCDetector` from Communications Toolbox.

~~~matlab
addpath(genpath('Codes'));
g = [1 0 1 1 0 1 1];
c = paccode(64, 32, g, 0, 'GA', 3.5);
u = repmat([1; 0; 0; 1], 8, 1);
x = c.encode(u);
llr = 10 * (1 - 2*x);
assert(isequal(c.SCL_decoder(llr, 4), u));
assert(isequal(c.Fano_decoder(llr, zeros(1,64), 1), u));
assert(isequal(c.Viterbi_decoder(llr, 4), u));
~~~

All three assertions should pass. The example maps binary 0 to +1 and 1 to −1, so the signs of the equal-magnitude log-likelihood ratios (LLRs) represent a noiseless channel. The fourth constructor argument sets the CRC length, here zero. The last two inputs select the GA construction and its design SNR in dB.

## Run the short examples and tests

~~~matlab
run('test.m')
run('test_viterbi.m')
~~~

[`test.m`](test.m) uses RM-Polar construction and the Fano decoder with GA-based bias. [`test_viterbi.m`](test_viterbi.m) uses GA construction and list Viterbi with `L = 4`. Each runs eight seeded noisy frames of length 128 and prints the number of frame errors. Use these examples to check the calls. Estimating an error rate requires a larger experiment.

~~~matlab
addpath('tests');
run_pac_tests
~~~

The [regression suite](tests/run_pac_tests.m) checks lengths 64, 128 and 256, including equal and varying LLR magnitudes, zero and quantized LLRs, odd list sizes and configuration overrides. For short codes it compares full-list decisions against an exhaustive search over encoded messages. The CRC checks report a skip if the required classes are unavailable.

## How SCL resolves ties

For `A` active paths the decoder considers `2A` extensions and keeps exactly `min(L, 2A)`. It sorts by increasing metric, then by parent slot, then by input bit (0 before 1). This keeps the list within capacity when multiple paths share the cutoff metric. A cloned path uses the highest free slot. The final metric sort also preserves slot order on ties. CRC-aided selection takes the first valid path, falling back to the best metric when none passes.

## Configure a longer experiment

[`simulation.m`](simulation.m) runs BPSK over AWGN with GA construction, no CRC and Fano decoding. The [defaults](simulation_config.m) use `N = 64`, `k = 32`, a design SNR of 3.5 dB and **60,000 frames** at 3 dB. The script clears the current workspace. Save your work before starting it.

For a short trial, create `simulation.local.json` beside the script. If the file already exists, preserve your settings. The file is ignored by Git. A scalar frame count applies to every SNR point. An array must contain one count per point.

~~~json
{
  "N": 128,
  "k": 64,
  "snr_dB": [2.5, 3],
  "dsnr": 3.5,
  "n_iter": 2
}
~~~

Inspect the effective settings first. Run the second command only when ready.

~~~matlab
disp(simulation_config())
run('simulation.m')
~~~

`simulation_config('')` returns the public defaults without reading local settings. The script saves a timestamped MAT file in `results/` and plots FER. Record the effective configuration and random seed for comparisons. New MAT files stay local. [`draw.m`](draw.m) is a historical plotting script that expects `snr_dB` and `complexity` in the workspace. The [bound example](PPV%20Bound/example_per.m) is a separate calculation.

## References

1. E. Arıkan, [From Sequential Decoding to Channel Polarization and Back Again](https://arxiv.org/abs/1908.09594), 2019.
2. M. Rowshan, A. Burg, and E. Viterbo, [Polarization-Adjusted Convolutional (PAC) Codes: Sequential Decoding vs List Decoding](https://doi.org/10.1109/TVT.2021.3052550), *IEEE Transactions on Vehicular Technology*, vol. 70, no. 2, pp. 1434–1447, 2021.
3. M. Rowshan and E. Viterbo, “List Viterbi decoding of PAC codes,” *IEEE Transactions on Vehicular Technology*, vol. 70, no. 3, pp. 2428–2435, 2021.

### Related implementations

[PolarCodeDecodersInMatlab](https://github.com/YuYongRun/PolarCodeDecodersInMatlab) · [List Decoder for Polar Codes and PAC Codes](https://github.com/mohammad-rowshan/List-Decoder-for-Polar-Codes-and-PAC-Codes) · [List Viterbi Decoder for PAC Codes](https://github.com/mohammad-rowshan/List-Viterbi-Decoder-for-PAC-Codes) · [spectre](https://github.com/yp-mit/spectre)



