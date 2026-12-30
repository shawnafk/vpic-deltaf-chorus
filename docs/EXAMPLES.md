# 运行算例

先按 [编译指南](BUILD.md) 编译所需后端。[算例目录](../examples/) 提供每组完整输入卡。以下命令从仓库根目录执行。每次计算使用一个进程，指定新的输出目录。`--out` 相对于当前工作目录解析，已存在的目录会被拒绝。准备开放边界的输入和读取结果需要 NumPy，出图还需 Matplotlib。

## 1　先跑两个小算例

```bash
python3 examples/run.py --list
python3 examples/run.py --case open-smoke --backend cpu --dry-run
python3 examples/run.py --backend cpu --threads 4 --case smoke --out runs/cpu-smoke
python3 examples/run.py --backend cpu --threads 4 --case open-smoke --out runs/cpu-open
python3 tools/read_run.py runs/cpu-smoke
python3 tools/read_run.py runs/cpu-open --plot runs/cpu-open/overview.png
```

`smoke` 在均匀周期盒里检查场、热电流和粒子快照。完成时应有 201 帧场、201 帧电流及第 0、100、200 步的全粒子快照。`open-smoke` 还检查双侧平衡补给、正 $k$ 投影和左端弱波入射。200 步后，`boundary.csv` 末行的 `in_R` 和 `in_L` 应各为 16,000。该组只跑到 $t\Omega_0=8$，不会输出共振切片或长轨迹。

已编译 GPU 版本时可用相同初值复核。两后端的并行累加顺序不同，比较时先看场和电流的相对误差。

```bash
python3 examples/run.py --backend gpu --case smoke --out runs/gpu-smoke
python3 examples/run.py --backend gpu --case open-smoke --out runs/gpu-open
python3 tools/read_run.py runs/cpu-smoke --compare runs/gpu-smoke
python3 tools/read_run.py runs/cpu-open --compare runs/gpu-open
```

`--threads` 默认为 1，CPU 通过 OpenMP 和 Kokkos 设置线程数，GPU 保持 1 个主机线程。`--steps N` 可缩短任一算例，N 为正整数且不超过合并配置后的步数。缩短正式算例仍会分配正式规模的粒子数组。`--dry-run` 只打印生效参数，不创建目录，也不需要已经编译好程序。

## 2　检查零响应与线性增长

以下算例使用 `build/<backend>/vpic-df`。默认空间步长 $0.05\,c/\Omega_0$，时间步长 $0.02/\Omega_0$，256 个空间格。PPC 为每格初始热标记数。

| 算例 | PPC | 步数 | 目的 |
|---|---:|---:|---|
| `smoke` | 256 | 200 | 周期边界短测，每步写场 |
| `zero` | 256 | 2,500 | 零波种子、镜场、粒子反射、场吸收。波场、扰动电流和 δf 权重应保持为零 |
| `cold` | 16 | 5,000 | 热标记量 W 为零，热电流不反馈。轨道和扰动权重仍会演化 |
| `linear` | 256 | 15,000 | 周期单模增长，适合先在 CPU 上拟合 |
| `linear-hi` | 2,048 | 15,000 | 同一模式、较高粒子数，用于采样敏感性检查 |
| `nonlinear` | 256 | 14,000 | 种子振幅 $10^{-4}B_0$、时间步长 $0.04/\Omega_0$，每 50 步存抽样轨迹 |

```bash
python3 examples/run.py --backend cpu --case zero --threads 4 --out runs/cpu-zero
python3 examples/run.py --backend cpu --case linear --threads 4 --out runs/cpu-linear
python3 tools/read_run.py runs/cpu-zero
python3 tools/read_run.py runs/cpu-linear
```

`linear` 和 `linear-hi` 的 $n_h/n_c=0.02$，$\omega_{pe}/\Omega_0=5$，平行、单个垂直分量的热速标准差分别为 $0.15c$ 和 $0.30c$。初始模式 $m=7$，磁振幅 $10^{-7}B_0$。按 $B_x+iB_y\propto e^{i(\omega t-kz)}$ 的约定，正向模位于 NumPy FFT 的 `-7` 索引。下面从完整 15,000 步结果中拟合场振幅的增长率。

```bash
python3 - <<'PY'
import numpy as np
from tools.read_run import Run

r = Run("runs/cpu-linear")
a = r.fields[:, :, 0] + 1j*r.fields[:, :, 1]
mode = np.fft.fft(a, axis=1)[:, -r.config["mode"]] / r.config["nz"]
use = (r.t >= 80) & (r.t <= 260)
gamma = np.polyfit(r.t[use], np.log(abs(mode[use])), 1)[0]
omega = np.polyfit(r.t[use], np.unwrap(np.angle(mode[use])), 1)[0]
print("omega/Omega0 =", omega, "gamma/Omega0 =", gamma)
PY
```

均匀双麦氏热电子与冷流体的连续线性参考约为 $\omega/\Omega_0=0.3153$、$\gamma/\Omega_0=0.0154$。离散网格和有限粒子数会使拟合结果偏移。可用 `linear-hi` 复查。这里拟合的是振幅，若使用磁功率拟合斜率应除以 2。

## 3　对照开放边界的合声波模拟

以下算例使用 `build/<backend>/vpic-chorus`。建议用 `open-smoke` 验证安装后再运行正式组。正式组 6,528 格、2,048 PPC、13,369,344 个初始热标记、65,000 步，$\Delta t\,\Omega_0=0.04$。完整场、电流、切片及轨迹会占用数 GiB，建议每组预留至少 8 GiB 磁盘。`open-smoke` 保留空间网格与探头位置，将 PPC 降到 32，并只运行 200 步。

| 算例 A / B | 平衡粒子入口 | 右端热电流衰减 | 左端持续弱波入射 |
|---|---|---|---|
| `right` / `right2` | 右 | 关 | 关 |
| `steady` / `steady2` | 左、右 | 关 | 关 |
| `mask` / `mask2` | 左、右 | 开 | 关 |
| `match` / `match2` | 左、右 | 开 | 开 |

```bash
python3 examples/run.py --backend gpu --case mask --out runs/mask
python3 examples/run.py --backend gpu --case match --out runs/match
python3 tools/read_run.py runs/mask --plot runs/mask/overview.png
python3 tools/read_run.py runs/match --plot runs/match/overview.png
```

`mask` 与 `match` 用相同种子和粒子补给，仅改变左端波入射。A 组初始种子与入口种子分别为 42、943729，B 组为 107、93281。两端出射粒子均吸收，开启的入口每步各补入 80 个零扰动标记，注入质量按物理通量设定。比较 `right` 和 `steady` 时注意，前者无法维持从左端进入的正速度背景电子。

开放组均采用 $n_h/n_c=0.008$，初始频率 $0.30328825\,\Omega_0$，赤道磁振幅约 $4.77\times10^{-8}B_0$，背景磁场 $B/B_0=1+3.30034254\times10^{-6}(z\Omega_0/c)^2$。初始微弱波已选定载频，程序没有预设扫频。`match` 还从左端持续补入同频弱波。分析时需区分初始波放大、持续波入射与从随机噪声选频。

## 4　输入、输出与复算记录

1. [算例目录](../examples/) 中的 JSON 文件给出各组完整预设。[cases.py](../examples/cases.py) 负责加载和校验。`run.py` 用独立子进程传入各项数值，清除继承的同名算例参数。改变物理参数时应明确记录新配置。尤其注意开放组的作用量切片、探头位置、衰减长度和跟踪时间也依赖算例设计。
2. [whistler.py](../examples/whistler.py) 为开放组按离散色散构造相位积分和极化关系。`profile.f32` 有 `NZ+1` 行，每行八个小端 float32，依次为格心 B 的 x、y 分量，节点 E 的 x、y 分量，前半步冷电流的 x、y 分量，最后两个数为零。末行的格心 B 为补零。`drive.par` 依次保存角频率、体电流驱动时长 0、赤道参考磁振幅。`controls.txt` 记录 `INCOMING`、`MASK_HOT`、`ENDS`，`source.json` 记录初态和诊断设置。
3. [run.py](../examples/run.py) 在输出目录写 `run.json`，包含算例、后端、线程数、可执行文件相对路径、二进制 SHA-256 和完整生效参数。另存的 `parameters.json` 可配合原算例名传给 `--config` 复算，见[配置参考](CONFIG.md)。`run.log` 保存程序日志。`start` 与 `finished` 使用 UTC，只有程序成功返回且 `weights.csv` 记录到最后一步才写 `finished`。失败目录会保留供排查。数据列、采样时刻和读取方法见 [输出说明](OUTPUT.md)。

## 5　独立验证

按 [数值验证](VALIDATION.md) 复算线性斜率、粒子电流及相空间分布。对正式开放组，先在 [边界条件](BOUNDARIES.md) 中核对入流账、阻尼层和方向投影，再比较不同算例。
