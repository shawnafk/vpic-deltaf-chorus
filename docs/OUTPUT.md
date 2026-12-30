# 输出格式与核查

从仓库根目录运行以下命令。目录名对应启动算例时指定的 `--out`。CPU 和 GPU 使用相同的记录布局。读数与对比只依赖 NumPy，`--plot` 另需 Matplotlib。

```bash
python3 tools/read_run.py runs/cpu-smoke
python3 tools/read_run.py runs/cpu-smoke --plot smoke.png
python3 tools/read_run.py runs/cpu-smoke --compare runs/gpu-smoke --rtol 1e-4
```

默认检查二进制帧长度、数值有限性、`weights.csv` 的起止步、可对齐帧的磁场均方根，以及开放边界的标记数和质量收支。程序分块扫描数据，完整诊断目录可能需要读取数 GiB。正常退出时显示 `PASS`。输出不全时先检查 `run.log`。

`--compare` 要求两组的网格、步长、总步数和场输出间隔相同。分别计算 B、E、热电流和冷电流的全记录相对误差
$\lVert X-Y\rVert_2 / \max(\lVert X\rVert_2,\lVert Y\rVert_2)$，两个记录全为零时记为零。电流比较跳过初始帧。仅指定 `--compare` 时打印误差，指定 `--rtol` 后任一项超限会以非零状态退出。上面的阈值仅为短算例示范。先核对两次的 `run.json`，尤其是种子和边界条件。并行沉积的舍入顺序和开放粒子的槽位分配可能不同，长时非线性计算还应比较频率、振幅演化和统计分布。

## 从 Python 读取

```python
from tools.read_run import Run
import numpy as np

r = Run("runs/cpu-smoke")
print(r.config["dt"], r.fields.shape)
print("最后场帧的归一化时间", r.t[-1])
bw = r.fields[-1, :, 0] + 1j*r.fields[-1, :, 1]
print("最后场帧的磁场 RMS", np.sqrt(np.mean(abs(bw)**2)))
if len(r.t) > 1:
    print("同一帧索引下的电流时间", r.t_j[-1])
    jh = r.currents[-1, :, 0] + 1j*r.currents[-1, :, 1]
if r.hot_steps:
    particles = r.hot(r.hot_steps[-1])
    print("末次快照前五个标记", particles[:5])
if r.cut_steps:
    print("末次切片的标记数", len(r.cut(r.cut_steps[-1])))
```

`Run` 返回只读内存映射，适合按帧取数。`r.z_b` 是 B 格心坐标，`r.z` 是 E 和 J 节点坐标。`r.weights`、`r.boundary` 为 CSV 行字典列表，值按字符串保存。未启用的 `r.tracks`、`r.probes`、`r.endnode`、`r.ids`、`r.orbits` 和 `r.boundary` 为 `None`。只想读取数据时无需扫描所有二进制文件，显式调用 `r.check()` 可执行命令行的完整检查。

## 运行记录

| 文件 | 用途 |
|---|---|
| `run.json` | 示例启动器记录的算例名、后端、线程数、实际环境参数和可执行文件的 SHA-256 |
| `parameters.json` | 生效输入的完整副本，保留大写数值键。可用于 `--config` 复算 |
| `config.json` | 求解器记录的网格、热电子分布、输出步距和种子。名称映射为 `FS → fstride`、`PS → pstride`、`TS → tstride`、`GAP → tracegap` |
| `run.log`、`start`、`finished` | 标准输出与错误、启动和正常完成时间。仅有 `start` 时检查运行状态 |
| `weights.csv` | `step,time,b_rms,b_peak,w_rms,w_min,w_max,wall_s`。全域横波磁场 RMS 与峰值，标记扰动权重 RMS 与极值，诊断累计墙钟秒数。记录第 0 步、首个 FS 步、REPORT 的整数倍及末步 |

采用 $c=|q_e|=m_e=\epsilon_0=\Omega_0=1$。时间单位为 $1/\Omega_0$，长度单位为 $c/\Omega_0$，速度单位为 $c$，电磁场单位分别为 $c B_0$ 和 $B_0$，电流密度单位为 $\epsilon_0 c B_0\Omega_0$。$\Omega_0$ 是参考电子回旋角频率的绝对值。外加镜场 $b(z)=1+\mathrm{CURV}\,z^2$ 单独用于推进，场文件只含横向波动。

## 场和电流

二进制文件无头。小端主机上用 NumPy 的 `<f4` 读取 `.f32`，用 `<i4` 读取 `.i32`，按 C 顺序重塑，末维变化最快。令 $N=\mathrm{NZ}$、$S=\mathrm{STEPS}$、$F=1+\lfloor S/\mathrm{FS}\rfloor$。第 $m$ 帧对应步号 $n=m\,\mathrm{FS}$。当末步不是 FS 的整数倍时，最后一帧早于 `weights.csv` 的最后一行。

| 文件 | 形状 | 末维列顺序 |
|---|---|---|
| `fields.f32` | `[F, N, 4]` | Bx, By, Ex, Ey |
| `currents.f32` | `[F, N, 4]` | Jhx, Jhy, Jcx, Jcy，前两列热电子，后两列冷电子 |
| `endnode.f32` | `[F, 4]` | 开放算例最右端第 N 节点的四个电流分量 |

- 对数组索引 $j=0,\ldots,N-1$，节点 $z_j=(j-N/2)\,\mathrm{DZ}$ 处保存 E 与 J，格心 $z_j+\mathrm{DZ}/2$ 处保存 B。要对齐到内部节点，可先取左右格心 B 的平均。非周期边界不能直接用 `np.roll` 把域两端连起来。
- B 和 E 对应 $n\,\mathrm{DT}$，J 对应 $(n-1/2)\,\mathrm{DT}$。相差半个**推进步**，与输出间隔 FS 无关。第 0 帧尚无有效热粒子沉积。分析相位或功率时要在共同的空间和时间位置做投影。
- 热电流已经乘过节点的 $b(z)$，开放组若启用 `MASK_HOT` 还乘过右端衰减系数。单向算例保留投影前的热电流诊断，冷电流记录已投影。要重建进入安培方程的热电流，先接上 `endnode.f32`，对 $N+1$ 个节点上的 $J_{hx}+iJ_{hy}$ 做与求解器一致的方向投影。约定 $B_x+iB_y\propto e^{i(\omega t-kz)}$，正 $k$ 对应 NumPy FFT 的负频率索引，去除零模和偶数长度的 Nyquist 模。

## 标记权重与固定槽位输出

粒子记录均为 `[z, vx, vy, vz, W, w]`。第 2 至 4 列的速度分量以 $v/c$ 存储。$W$ 为标记代表的单位磁通粒子量，$w=\delta f/f=1-f_0/f$。电子贡献的带符号沉积权重为 $-Ww$。$w$ 可小于 −1。相空间箱内若要估算 $\delta f/f_0$，分子为 $\sum Ww$，分母为 $\sum W(1-w)$，所选空间窗、坐标变换的权重应同时作用在分子和分母，并排除低采样箱。

| 文件 | 条件与形状 |
|---|---|
| `hot_XXXXXXXX.f32` | PS 大于 0 时，自第 0 步起每 PS 步保存全量快照。文件名中的八位数是步号。每个文件形状为 `[N*HOT, 6]`，共 `24*N*HOT` 字节 |
| `tracks.f32` | TS 大于 0 时，自第 0 步起每 TS 步追加一次。形状为 `[1+S//TS, 1+(N*HOT-1)//GAP, 6]`。按固定索引 0、GAP、2×GAP 等抽样 |

上述文件的 z 在整步，速度和扰动权重在前半步。初始速度已做半步回退，初始 $w=0$ 对应 $t=0$。无跨壁反射的漂移段可用 $z-\tfrac12v_z\mathrm{DT}$ 对齐到速度时刻，周期边界需处理回绕。开放算例回收槽位，因此禁用 PS 和 TS。

## 开放边界诊断

`source.json`、`drive.par`、`profile.f32` 和 `controls.txt` 是启动器生成的初值与边界记录。`profile.f32` 形状为 `[N+1,8]`，含格心 B 两列、节点 E 两列、半步冷电流两列和两列保留量。最右端缺少对应格心，最后一行的 B 以零填充。`noise.json` 记录探针、切片和体积驱动设置，左端是否维持弱波入射需看 `INCOMING`。`projection.json` 记录波数方向，`reservoir.json` 记录入流端数、槽位容量、每步通量和入射标记质量。

| 文件 | 条件与布局 |
|---|---|
| `probes.f32` | `[1+S//PROBE, 6, 4]`。按 `noise.json` 的 `probes` 顺序，取距离指定位置最近的节点。Bx、By 已从相邻格心平均到节点，后两列为 Ex、Ey。全部位于整步 |
| `cut_XXXXXXXX.f32` | 自第 20000 步起，在 CUT 大于 0 且步号可被 CUT 整除时写出。每个文件形状为 `[文件字节数//24, 6]`。位置在整步，记录顺序随帧变化。不能按行号跨帧追踪 |
| `ids.i32` | 第 30000 步选取标签，形状为 `[标签数, 2]`。第一列为零基槽号，第二列为带符号出生步，初始标记为 0，右端补入为正，左端补入为负 |
| `orbits.f32` | 第 30000 步至 `min(S,65000)`，每 50 步输出。形状为 `[帧数, 标签数, 6]`，每帧按 `ids.i32` 顺序保存。位置已经回退半步，与速度及权重同一时刻。粒子离域或槽位换人后整行填零，使用 `W>0` 筛选有效记录 |
| `boundary.csv` | 与 `weights.csv` 同步。检查 `live = n0 + in_R + in_L - lost_R - lost_L`、`live + free = capacity` 和 `err`。质量账包含入射与吸收，按标记质量 W 计算 |

当前切片为合声波算例的专用抽样，覆盖 $z=0,20,56$ 各自前后 6 个长度单位，并对速度和作用量筛选。轨迹从上游 $20\le z\le200$ 的部分活动槽位中按速度与作用量选取。两者都只用于诊断，不能代表全域电子总数。短算例 `open-smoke` 只有 200 步，没有切片和轨迹文件是正常的。

`boundary.csv` 中 `pass_neg/pos` 和 `trapped_neg/pos` 来自赤道附近的静磁镜通过条件，`neq` 是标记质量的空间覆盖度。判断波致俘获还需核对波相对相位和同一标记的轨迹。
