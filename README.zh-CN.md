# PAC-codes

[English](README.md) · **简体中文** · [经典参考版 v1.0.0](https://github.com/barryu9/PAC-codes/tree/v1.0.0)

这个 MATLAB 工程实现了极化调整卷积码（PAC 码）。通过同一个 [`paccode` 类](Codes/paccode.m)可以完成构造和编码，比较连续消除列表（SCL）译码、Fano 译码和列表 Viterbi 译码。仓库还包含 CRC 辅助 SCL 译码和[有限码长性能界](PPV%20Bound)计算程序。

后续模块化实现见 [PAC-Codes-Matlab](https://github.com/barryu9/PAC-Codes-Matlab)。本经典版保留早期的类接口、列表 Viterbi 实现和九份[历史实验结果](results)。两个项目包含同名辅助函数，建议分别设置 MATLAB 路径。

## 先译一帧

示例已在 MATLAB R2025a 下验证。请从仓库根目录开始。GA 和 RM-Polar 构造需要 Signal Processing Toolbox 的 `bitrevorder`。CRC 辅助译码还用到 Communications Toolbox 中的 `comm.CRCGenerator` 与 `comm.CRCDetector`。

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

三条断言应全部通过。示例把 0 映射为 +1，把 1 映射为 −1，用等幅对数似然比（LLR）的符号表示无噪声接收结果。构造函数的第四个参数是 CRC 长度，此处取零。最后两个参数指定 GA 构造和以 dB 为单位的设计信噪比。

## 短示例和回归测试

~~~matlab
run('test.m')
run('test_viterbi.m')
~~~

[`test.m`](test.m) 采用 RM-Polar 构造和基于 GA 估计偏置的 Fano 译码。[`test_viterbi.m`](test_viterbi.m) 采用 GA 构造和 `L = 4` 的列表 Viterbi 译码。两个脚本分别用固定随机种子运行 8 帧码长为 128 的有噪声样本，打印错误帧数。示例用于检查接口，估计误帧率需要更多样本。

~~~matlab
addpath('tests');
run_pac_tests
~~~

[回归测试](tests/run_pac_tests.m)覆盖码长 64、128、256，包括等幅和非等幅 LLR、全零和量化 LLR、奇数列表长度以及仿真参数覆盖。对于短码，测试会穷举所有信息序列并编码，独立核对全列表译码结果。缺少所需的 CRC 类时，测试会明确提示跳过该项。

## SCL 如何处理同分路径

当前有 `A` 条活跃路径时，译码器从 `2A` 个扩展中恰好保留 `min(L, 2A)` 个。先按路径度量从小到大排列，同分时优先选择槽号较小的父路径，同一父路径优先选择输入比特 0。因此，截断位置出现同分也不会超出列表容量。复制路径时使用编号最大的空闲槽。最终判决时，度量相同的路径按槽号顺序排列。使用 CRC 时返回第一条通过校验的路径，若均未通过则返回度量最小的路径。

## 配置较长的仿真实验

[`simulation.m`](simulation.m) 在 AWGN 信道上运行 BPSK 仿真，使用 GA 构造和无 CRC 的 Fano 译码。[默认参数](simulation_config.m)为 `N = 64`、`k = 32`、设计信噪比 3.5 dB，在 3 dB 下运行 **60,000 帧**。脚本会清空当前 MATLAB 工作区，请先保存需要保留的变量。

短时试跑可在脚本同级目录创建 `simulation.local.json`。如果文件已存在，请保留自己的设置。Git 会忽略该文件。`n_iter` 为标量时，各信噪比点使用相同帧数。使用数组时，每个信噪比点需对应一个帧数。

~~~json
{
  "N": 128,
  "k": 64,
  "snr_dB": [2.5, 3],
  "dsnr": 3.5,
  "n_iter": 2
}
~~~

先执行第一行查看实际生效的设置，确认后再运行第二行。

~~~matlab
disp(simulation_config())
run('simulation.m')
~~~

`simulation_config('')` 可跳过本地配置直接查看公开默认值。脚本把结果保存为 `results/` 中带时间戳的 MAT 文件并绘制误帧率曲线。对比实验时建议记录生效参数与随机种子。新增的 MAT 文件保留在本地。[`draw.m`](draw.m) 是依赖工作区变量 `snr_dB` 和 `complexity` 的历史绘图脚本。[性能界示例](PPV%20Bound/example_per.m) 需独立运行。

## 参考文献

1. E. Arıkan, [From Sequential Decoding to Channel Polarization and Back Again](https://arxiv.org/abs/1908.09594), 2019.
2. M. Rowshan, A. Burg, and E. Viterbo, [Polarization-Adjusted Convolutional (PAC) Codes: Sequential Decoding vs List Decoding](https://doi.org/10.1109/TVT.2021.3052550), *IEEE Transactions on Vehicular Technology*, vol. 70, no. 2, pp. 1434–1447, 2021.
3. M. Rowshan and E. Viterbo, “List Viterbi decoding of PAC codes,” *IEEE Transactions on Vehicular Technology*, vol. 70, no. 3, pp. 2428–2435, 2021.

### 相关实现

[PolarCodeDecodersInMatlab](https://github.com/YuYongRun/PolarCodeDecodersInMatlab) · [List Decoder for Polar Codes and PAC Codes](https://github.com/mohammad-rowshan/List-Decoder-for-Polar-Codes-and-PAC-Codes) · [List Viterbi Decoder for PAC Codes](https://github.com/mohammad-rowshan/List-Viterbi-Decoder-for-PAC-Codes) · [spectre](https://github.com/yp-mit/spectre)
