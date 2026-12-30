# 数值验证与参考结果

以下参考值来自这套代码的 CPU 计算。数值用于核对安装和追查改动，不能代替对具体物理结论的收敛性检验。

## 1　快速回归

从仓库根目录运行。前四项无需编译 VPIC，第 1 项只用标准库，后续分析所需软件包见 [requirements.txt](../requirements.txt)。

```bash
python3 tests/test_cases.py
python3 tests/test_orbit.py
python3 tools/audit_markers.py --self-test
python3 tools/linear_check.py --self-test
```

- [输入测试](../tests/test_cases.py) 检查配置合并、非法参数、成对算例和环境变量隔离。
- [轨道测试](../tests/test_orbit.py) 从 `src/deltaf.hpp` 读取源项和权重公式，用独立 RK4 轨道与平衡分布导数核对。它只验证公式和积分阶数，不调用编译后的内核。
- [粒子沉积测试](../tools/audit_markers.py) 用分段线性形函数检查跨格、回绕和安培方程的符号。
- [色散与拟合测试](../tools/linear_check.py) 检查连续色散关系、实轴积分和已知增长率的合成波。

[完成编译](BUILD.md)后可运行端到端回归，任选一条命令。`--extended` 包含短测。脚本使用临时目录，结束时自动清理。需要保留日志或图件时，按下一节独立启动。

```bash
python3 tests/regression.py --backend cpu --threads 4
python3 tests/regression.py --backend cpu --threads 4 --extended
```

[回归脚本](../tests/regression.py) 先对每次计算执行 `Run.check()`，再核对物理量。快速组检查粒子与网格热电流积分、开放端出入账、B 与冷电流的谱方向。扩展组另含零响应、冷流体离散色散及线性增长窗口。不同硬件的并行累加次序可能不同，判据使用数值容差。

## 2　保留输出并复算图件

下面使用新的输出目录。若已有完整数据，只运行对应的读取或分析命令。绘图和拟合程序会更新同名的分析文件。

```bash
for name in smoke open-smoke zero cold linear linear-hi nonlinear
do
  python3 examples/run.py --case "$name" --threads 4 --out "runs/check-$name" || break
  python3 tools/read_run.py "runs/check-$name" || break
done

python3 tools/audit_markers.py runs/check-smoke runs/check-zero
python3 tools/linear_check.py --theory --mode 7 --nh 0.02
python3 tools/linear_check.py runs/check-linear
python3 tools/linear_check.py runs/check-linear-hi
python3 tools/phase_space.py runs/check-nonlinear
```

| 分析文件 | 内容与适用范围 |
|---|---|
| `markers.json` | `smoke` 的逐格电流重建和安培方程残差，`zero` 的速度平方与磁矩漂移。跨格电流重建只对周期组执行 |
| `fit.json`、`linear_check.png` | 均匀周期单模的理论根和分窗拟合。`forward.raw_fit` 用原始序列，`forward.fit` 用解调后 Hann 平滑序列 |
| `weight_check.json`、`phase_space.png` | 均匀周期非线性算例的独立权重重建与相空间分箱。依赖固定粒子槽位与时间对齐的全量快照 |

### 线性对照

拟合 $B_x+iB_y$ 的 `-7` 空间 FFT 分量，窗口 $80\le t\Omega_0\le260$。下表列未平滑结果。连续参考由 `linear_check.py --theory` 求得，未计入网格色散。冷流体专用算例 `cold` 则应对照离散根。

| 算例 | 每格初始热标记 | $\omega/\Omega_0$ | $\gamma/\Omega_0$ |
|---|---:|---:|---:|
| 连续色散关系 | — | 0.3153185 | 0.0154047 |
| `linear` | 256 | 0.3141119 | 0.0156431 |
| `linear-hi` | 2,048 | 0.3148990 | 0.0155111 |

![正向与反向模式的振幅，正向相位和增长率随拟合窗口的变化](figures/linear_check.png)

图中 `linear` 使用宽度 12 的 Hann 窗，显示平滑拟合及五个重叠子窗。子窗共享样本，不能将其视为独立随机实现。

### 非线性权重

![非线性算例的模振幅、重建误差和相空间权重](figures/phase_space.png)

[phase_space.py](../tools/phase_space.py) 从同一标记的速度重建平衡分布比，检查 $1-f_0/f$。末步权重相对二范数误差约 $2.31\times10^{-4}$。下方两帧选自主模磁功率占比超过 95% 的时刻，色标为 $\sum Ww/\sum W$，表示箱内平均扰动权重。若要估计 $\delta f/f_0$，分母应改为 $\sum W(1-w)$。判别俘获还要核查单粒子相对相位的时间演化。

## 3　验证范围

本次平台为 macOS arm64、Apple Clang 21、CMake 4.0.2、Open MPI 5.0.7、OpenMP、FFTW 3.3.11。Python 3.12 环境使用 NumPy 2.4.6、SciPy 1.15.2 和 Matplotlib 3.11.1。分别从 Git 固定提交和本地 Git 归档完成 CPU 构建。表中除配置覆盖示例外均使用 4 个 CPU 线程。

| 检查 | 运行长度 | 观测结果 |
|---|---:|---|
| `smoke` | 200 步 | 第 100、200 步逐格热电流重建合并相对 L2 误差约 $1.40\times10^{-6}$，总电流与安培反算相对误差约 $2.05\times10^{-7}$ |
| `open-smoke` | 200 步 | 左右各补入 16,000 个标记，末步存活 240,448 个，独立复算的质量收支最大绝对残差约 $3\times10^{-13}$ |
| `zero` | 2,500 步 | 已存波场、电流、扰动权重为零 |
| `cold` | 5,000 步 | 热电流为零，冷模角频率约 0.3183641 |
| `linear`、`linear-hi` | 各 15,000 步 | 见线性对照表 |
| `nonlinear` | 14,000 步 | 5 份全量快照、281 帧抽样轨迹，权重重建见上图 |
| `right`、`steady`、`mask`、`match` 及后缀 `2` 的四组 | 每组前 10 步 | 原网格、原粒子数，检查初态、推进、边界计数和文件布局。每个已启用的入口累计补入 800 个标记 |

复查正式开放组的短测时，可对每个算例运行以下两行并换用新的目录名。

```bash
python3 examples/run.py --case match --threads 4 --steps 10 --out runs/check-match
python3 tools/read_run.py runs/check-match
```

这八个短测尚未到达切片和轨迹采样时刻。正式组 65,000 步的长时演化和 CUDA 后端均未在本次验证中覆盖。
