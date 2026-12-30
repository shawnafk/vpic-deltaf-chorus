# VPIC-δf Chorus

基于 [VPIC-Kokkos](https://github.com/lanl/vpic-kokkos) 的一维三速度分量（1D3V）合声波模拟程序。热电子保留回旋相位，按非相对论全轨道推进，用 δf 权重沉积扰动电流。冷电子采用线性流体响应，离子固定，场求解保留横向分量。

[算例目录](examples/) · [使用教程](docs/EXAMPLES.md) · [配置参考](docs/CONFIG.md) · [δf 模块](docs/DELTAF.md) · [边界条件](docs/BOUNDARIES.md) · [输出格式](docs/OUTPUT.md) · [数值验证](docs/VALIDATION.md)

## 从两个短算例开始

**先跑 `smoke` 检查周期盒，再跑 `open-smoke` 检查合声波开放边界。** 两者均为 200 步。每次只用一个 MPI 进程，CPU 可用 OpenMP 多线程，GPU 使用单张 NVIDIA 显卡。每个 `--out` 都要指定新目录。

以下命令适用于已装好 C++17、CMake、MPI、OpenMP 和 FFTW3 的 Linux 环境。首次构建会下载固定版本的 VPIC 和 Kokkos。安装依赖、macOS、CUDA 和离线构建见 [编译指南](docs/BUILD.md)。

```bash
git clone https://github.com/shawnafk/vpic-deltaf-chorus.git
cd vpic-deltaf-chorus
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

python3 examples/run.py --list
./build.sh cpu
python3 examples/run.py --case smoke --threads 4 --out runs/cpu-smoke
python3 tools/read_run.py runs/cpu-smoke
python3 examples/run.py --case open-smoke --threads 4 --out runs/cpu-open
python3 tools/read_run.py runs/cpu-open --plot runs/cpu-open/overview.png
```

两个检查都应打印 `PASS`。周期算例有 201 帧场和 3 份全粒子快照。开放算例的终点为 $t\Omega_0=8$，左右入口各累计补入 16,000 个标记。若只做安装验证，可在编译后运行 `python3 tests/regression.py --threads 4`，脚本会在临时目录运行这两个算例并自动核对。

## 选择物理问题

| 目标 | 算例与输入文件 | 关键条件 |
|---|---|---|
| 核对权重和电流沉积 | [smoke](examples/fixed/smoke.json) · [zero](examples/fixed/zero.json) | 周期单模，或镜场中零初波、反射粒子 |
| 测频率和线性增长率 | [cold](examples/fixed/cold.json) · [linear](examples/fixed/linear.json) · [linear-hi](examples/fixed/linear-hi.json) | 冷响应、256 或 2,048 个热标记每格 |
| 比较非线性权重和相空间 | [nonlinear](examples/fixed/nonlinear.json) | 周期盒，保存全量快照与抽样轨迹 |
| 测试双端补给和正波数投影 | [open-smoke](examples/open/open-smoke.json) | 6,528 格，每格 32 个初始热标记 |
| 分离边界对波增长的影响 | [right、steady、mask、match 及第二组种子](examples/open/) | 改变粒子入口、右端热电流衰减和左端入射波 |

正式开放组每次初始化 **13,369,344 个热标记，推进 65,000 步**。`--steps` 只缩短运行时间，仍会分配完整的粒子池。比较 `mask` 与 `match` 可单独检验持续弱波入射的影响。两者都预置同一载频，不能据此判断从噪声自发选频。

## 修改输入与复算

每个 [算例](examples/) 都有一份完整 JSON 配置。用 `--config` 覆盖部分参数，先加 `--dry-run` 检查最终输入。这一步无需编译。

```bash
python3 examples/run.py --case linear --config examples/configs/linear-short.json --dry-run
python3 examples/run.py --case linear --config examples/configs/linear-short.json --out runs/short
python3 examples/run.py --case linear --config runs/short/parameters.json --out runs/repeat
python3 tools/read_run.py runs/short --compare runs/repeat
```

`parameters.json` 可直接复用，`run.json` 另记录后端、线程数、程序路径和二进制 SHA-256。`config.json` 由求解器输出，字段及用途见 [输出说明](docs/OUTPUT.md)。

## 线性算例的参考结果

![周期线性算例的磁场傅里叶振幅、相位漂移和分窗增长率](docs/figures/linear_check.png)

图中是 CPU 实跑的 `linear` 算例。对 $80\le t\Omega_0\le260$ 的正向模做平滑拟合，得到 $\gamma/\Omega_0\simeq0.01564$。连续色散关系给出约 0.01540。拟合窗口、原始数据的拟合值、非线性相空间图及复算命令见 [数值验证](docs/VALIDATION.md)。

## 代码入口

| 位置 | 用途 |
|---|---|
| [src/](src/) | 两套输入卡、[δf 权重与源项](src/deltaf.hpp)、采样、粒子池和跨格沉积 |
| [oneway/](oneway/) | FFTW 或 cuFFT 实现的单向投影 |
| [build.sh](build.sh) · [scripts/](scripts/) | 固定上游版本，生成专用推进和边界代码，编译两个程序 |
| [examples/](examples/) | 15 个算例、局部覆盖配置、运行入口与开放初波生成器 |
| [tools/](tools/) · [tests/](tests/) | 读取、绘图、物理核查、参数测试和端到端回归 |
| [docs/](docs/) | 运行说明、模型与诊断参考 |

构建目录 `build/`、本地计算目录 `runs/` 和第三方源码副本不纳入版本控制。上游版本、版权声明及引用说明见 [第三方说明](THIRD_PARTY.md)。
