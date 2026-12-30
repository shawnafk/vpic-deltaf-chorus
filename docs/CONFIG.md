# 配置算例

[算例教程](EXAMPLES.md) · [δf 模型](DELTAF.md) · [边界条件](BOUNDARIES.md) · [输出格式](OUTPUT.md)

## 选预设，再覆盖参数

每个算例都有完整的 JSON 输入卡，分为[固定槽位](../examples/fixed/)和[开放粒子库](../examples/open/)两组。[cases.py](../examples/cases.py) 读取文件并检查参数。先用 `--case` 选模型与初值，再用 `--config` 指定要改的项。从仓库根目录执行以下命令，先看 [短线性算例的配置](../examples/configs/linear-short.json)，再检查合并后的 `parameters`。

```bash
python3 examples/run.py --list
cat examples/configs/linear-short.json
python3 examples/run.py --case linear --config examples/configs/linear-short.json --dry-run
python3 examples/run.py --case linear --config examples/configs/linear-short.json --out runs/linear-short
python3 tools/read_run.py runs/linear-short
```

配置文件是单层 JSON 对象。键名用大写，值写有限数值。整数项用 JSON 整数，开关用 0 或 1。例如 `{"SEED": 107, "FS": 5}` 更换初始随机种子并每 5 步保存一帧场。省略的键沿用所选算例的值。切换模型要更换预设，两组专用键不能混用。

`--config` 可以覆盖预设的 `STEPS`。若还指定 `--steps N`，则按 N 运行，N 必须在 1 到合并后的 `STEPS` 之间。后端、线程数和输出路径由命令行指定。`--out` 必须指向尚不存在的目录。

| 基础参数 | 可执行程序 | 对应算例 | 选择依据 |
|---|---|---|---|
| `BASE` | [`vpic-df`](../src/deltaf.cxx) | `smoke`、`zero`、`cold`、`linear`、`linear-hi`、`nonlinear` | 周期盒或反射粒子，研究零响应、单模增长或采样误差 |
| `OPEN` | [`vpic-chorus`](../src/chorus.cxx) | `open-smoke`、`right`、`steady`、`mask`、`match` 及后四者的 `2` 组 | 粒子吸收与补给、正波数投影、左端弱波入射对照 |

下表以 [linear.json](../examples/fixed/linear.json) 和 [steady.json](../examples/open/steady.json) 为两组参考值。`smoke`、`open-smoke` 等会修改其中若干项。运行前以 `--dry-run` 为准，运行后看 `run.json` 的 `parameters`。同一组参数也单独写入 `parameters.json`，可配合原算例名直接传给 `--config` 复算。求解器生成的 `config.json` 用小写字段，且只含部分参数，不能直接当作输入。启动器会清除继承的同名环境变量，避免旧的 shell 设置改变计算。

## 网格、时间与等离子体

长度用 $c/\Omega_0$，时间用 $1/\Omega_0$，速度用 $c$，磁场用赤道背景场 $B_0$。$\Omega_0$ 为赤道电子回旋角频率的绝对值。计算域以 $z=0$ 为中心，长度 $L=\mathrm{NZ}\,\mathrm{DZ}$。每次运行只用一个 MPI 进程。

| 键 | BASE | OPEN | 含义与限制 |
|---|---:|---:|---|
| NZ | 256 | 6528 | $z$ 方向格数，整数，至少 8。开放组还须容纳固定探头和轨迹选区 |
| DZ | 0.05 | 0.062438716278977194 | 空间步长，正数 |
| DT | 0.02 | 0.04 | 推进步长，正数，满足下式 |
| STEPS | 15000 | 65000 | 总推进步数，正整数，终止时间为 STEPS × DT |
| HOT | 256 | 2048 | 每格初始热标记数，正整数。初始总数 $N_0=\mathrm{NZ}\,\mathrm{HOT}$ |
| VPA | 0.15 | 0.15 | 平行速度标准差，正数 |
| VPE | 0.30 | 0.30 | 赤道处单个垂直速度分量的标准差，正数。两垂直分量合成速度的均方根为 $\sqrt{2}\,\mathrm{VPE}$ |
| NH | 0.02 | 0.008 | 赤道热、冷电子密度比 $n_h/n_c$。BASE 可取 0 做冷响应测试，OPEN 要求大于 0 |
| WPE | 5 | 5 | 冷电子等离子体角频率与 $\Omega_0$ 之比，正数 |
| BETA | 0 | 0 | 当前实现只接受 0。改变热速或各向异性应调整 VPA、VPE |
| CURV | 0 | 3.30034254e-6 | 镜场曲率系数，非负，$B_{\rm ext}(z)/B_0=1+\mathrm{CURV}\,z^2$ |
| SEED | 42 | 42 | 初始热标记随机种子，非负整数。BASE 的多模初相也由它派生 |

两个程序在初始化时都检查

$$
\mathrm{DT}\sqrt{2+\frac{1}{\mathrm{DZ}^2}+\frac{\mathrm{WPE}^2}{4}}<1 .
$$

减小 DZ 或增大 WPE 后要复查 DT。按上表取值，BASE 与 OPEN 的 DT 上限分别约为 0.04949 和 0.06146。该检查只筛除不合条件的输入，收敛性仍需通过改变步长、网格与标记数复核。

整数参数的上限为 2147483647。程序另要求 $N_0\le357\,913\,930$。OPEN 还要求 `N0 + 80 × ENDS × STEPS` 不超过 2147483647，以免累计计数溢出。实际规模还受内存、显存及诊断缓冲区限制。

## 边界与初波

| 公共键 | BASE | OPEN | 含义与限制 |
|---|---:|---:|---|
| PERIODIC | 1 | 0 | 1 要求 CURV 与 LAYER 均为 0。取 0 时 BASE 反射粒子，OPEN 吸收出射粒子。OPEN 只取 0 |
| LAYER | 0 | 20 | 每端阻尼层厚度，按长度计，$0\le\mathrm{LAYER}<0.49L$。BASE 取 0 时关闭附加阻尼。OPEN 保持 20 |
| SIGMA | 0.5 | 0.5 | 非负，层内最大衰减率，以 $\Omega_0$ 为单位。取 0 也会使 OPEN 的持续入射耦合消失 |

### BASE 专用

| 键 | 基础值 | 含义与限制 |
|---|---:|---|
| MODE | 7 | 中心模数 $m$，正整数，对应 $k=2\pi m/L$ |
| BAND | 0 | 非负整数半带宽 $p$，激发 $m-p$ 到 $m+p$ 共 $2p+1$ 个模式。要求 $m>p$ 且 $m+p<\lfloor\mathrm{NZ}/2\rfloor$ |
| WIDTH | 0 | 取 0 时无空间包络。正数时种子场乘以 $\exp[-z^2/(2\,\mathrm{WIDTH}^2)]$ |
| SEED_B | 1e-7 | 初始磁振幅参数，非负。每模振幅为 $\mathrm{SEED\_B}/\sqrt{2p+1}$，多模时各模初相随机 |

即使 `SEED_B=0`，仍检查模数范围。固定 `MODE` 加密网格时，保持 `NZ × DZ` 不变才能保留原来的物理波数。`zero` 已提供非周期、零初波、有限镜场的组合。`cold` 通过 `NH=0` 令热标记质量为零，仍要保留正的 `HOT`。

### OPEN 专用

| 键 | 基础值 | 含义与限制 |
|---|---:|---|
| DIR_K | 1 | 固定为 1，保留正 $k$。投影约定见[边界条件](BOUNDARIES.md) |
| ENDS | 2 | 1 仅右端补给，2 左右端均补给。两端始终吸收出射粒子 |
| INCOMING | 0 | 1 在左端阻尼层维持同频弱波，0 关闭持续补入。两种设置均有初始波 |
| MASK_HOT | 0 | 1 使热电流在距右端 190 个长度单位内逐渐衰减，0 关闭 |
| RESERVE | 0.35 | 额外槽位比例，$0<\mathrm{RESERVE}\le1$。`right` 使用 0.10 |
| IN_SEED | 943729 | 入口采样种子，非负整数。和 SEED 分开，便于分别控制初态与补给 |
| PROBE | 5 | 六处虚拟探头的采样步距，正整数 |
| CUT | 500 | 非负整数。0 关闭切片，否则从第 20000 步起在步号为 CUT 整数倍时取样 |

**开放组的固定设置会影响可比性。** [whistler.py](../examples/whistler.py) 生成初值，载频固定为 $0.30328825065\,\Omega_0$，矢势振幅参数为 `1.43983570284e-8`。`drive.par` 中的体电流驱动时长为 0。`INCOMING` 只控制边界。判断是否持续补波，应读 `run.json` 或 `controls.txt` 中的 `INCOMING`。

- 启动器固定 OPEN 的 NZ、DZ、DT、WPE、CURV、LAYER。入射恢复按厚度 20 和外侧缓冲长度 4 构造。切片与轨迹筛选公式中直接使用曲率、频率和 WPE 的参考值。若要换几何或色散关系，应同步修改 [chorus.cxx](../src/chorus.cxx)、初值脚本和启动器的参数检查，重新核对空间窗与物理时间。
- 探头取最靠近 $-60,-20,0,20,60,100$ 的内部节点。切片中心位于 $0,20,56$。轨迹在第 30000 步从 $20\le z\le200$ 区域筛选，此后每 50 步写一次，最晚到第 65000 步。`CUT=0` 不会关闭轨迹。
- 每个启用的入口每步补入 80 个标记。额外槽位数为 $\lceil N_0\,\mathrm{RESERVE}\rceil$，吸收后可回收。启动器要求预留量至少容纳第一步的补给。`open-smoke` 的 73114 个额外槽位足以容纳 200 步的 32000 个新标记。降低 `HOT` 会减少槽位，但不会降低每步补入数量。长算例应查看 `boundary.csv` 的 `free` 列，槽位耗尽会中止运行。

## 诊断采样与磁盘用量

| 键 | BASE | OPEN | 含义与限制 |
|---|---:|---:|---|
| FS | 10 | 10 | 保存场与电流的步距，正整数 |
| PS | 0 | 0 | 全量热标记快照步距，非负整数，0 关闭。OPEN 固定为 0 |
| TS | 0 | 0 | 固定槽位抽样轨迹步距，非负整数，0 关闭。OPEN 固定为 0 |
| GAP | 127 | 127 | 每隔多少个槽位取一个标记，即索引 0、GAP、2×GAP 等。即使 TS 为 0 也须为正整数 |
| REPORT | 1000 | 1250 | 权重与运行状态报告步距，正整数。第 0 步、首个 FS 步和末步也会记录 |

场与电流从第 0 步开始写，两个主文件共约 `32 × NZ × (1 + STEPS // FS)` 字节。若要保存末步场，令 `STEPS` 能被 `FS` 整除。每个全量粒子快照另占 `24 × NZ × HOT` 字节。仅缩短步数不能降低初始粒子内存需求。其余文件、时空交错和读取示例见[输出说明](OUTPUT.md)。
