# 边界条件与开放域对照

先按粒子出界后的去向选算例。周期盒用 `smoke`，镜面反射用 `zero`，需要吸收出射粒子并持续补入平衡电子时用 `open-smoke`。**只把 `PERIODIC` 改成 0 会让 `vpic-df` 的粒子在端点反射。** 开放粒子库由另一个可执行文件 `vpic-chorus` 实现。

下表仅列 $z$ 方向。两个程序均为单 MPI 进程、$1\times1\times N_z$ 网格。左、右端分别是 $z=-L/2,+L/2$，其中 $L=N_z\Delta z$。长度以 $c/\Omega_0$ 为单位，时间以 $1/\Omega_0$ 为单位。

| 程序和预设 | `PERIODIC` | 出射热标记 | 新标记 | 波场与电流 |
|---|---:|---|---|---|
| `vpic-df` 的 `smoke`、`cold`、`linear`、`linear-hi`、`nonlinear` | 1 | 从另一端回到域内 | 无 | 周期，合并接缝处电流，无方向投影 |
| `vpic-df` 的 `zero` | 0 | 两端镜面反射 | 无 | 两端吸收场，叠加阻尼层，无方向投影 |
| `vpic-chorus` 的 `open-smoke` 及正式开放组 | 0 | 两端吸收，回收槽位 | 右端或两端 | 两端吸收场，叠加阻尼层，正 $k$ 投影，可选左端弱波和右侧热电流衰减 |

## 1. 选择成对的开放算例

| 预设 | `ENDS` 粒子入口 | `MASK_HOT` 右侧热电流衰减 | `INCOMING` 左端持续弱波 |
|---|---|---:|---:|
| `right`、`right2` | 1，右端 | 0 | 0 |
| `steady`、`steady2` | 2，两端 | 0 | 0 |
| `mask`、`mask2` | 2，两端 | 1 | 0 |
| `match`、`match2` | 2，两端 | 1 | 1 |
| `open-smoke` | 2，两端 | 1 | 1 |

- **左端补入电子有什么影响？** 比较 `right2` 和 `steady2`。两者都用 `RESERVE=0.35`。`right` 与 `steady` 也可比较，但预留槽位比例分别为 0.10 和 0.35。`ENDS=1` 时左端持续吸收，向右运动的通过粒子失去来自左侧的补给，可跟踪 `pass_pos` 和 `eq_from_L`。
- **右侧衰减是否影响波增长？** 比较 `steady` 和 `mask`，保持粒子入口与初始波相同。
- **持续弱波是否改变演化？** 比较 `mask` 和 `match`。二者均有初始波，即便 `INCOMING=0` 也保留初始载频。不能用这组对照判断纯噪声能否自发选频。

后缀 `2` 同时改变初始采样种子 `SEED` 和入口种子 `IN_SEED`。对照时保持后缀一致。`open-smoke` 沿用 `match` 的边界开关，粒子数和时长已缩减，只用于短测。

## 2. 粒子怎样出入

### 周期与反射

[基础输入卡](../src/deltaf.cxx)只允许均匀周期盒使用 `PERIODIC=1`，需同时设 `CURV=0`、`LAYER=0`。非周期时，标记碰到端面会翻转 $v_z$ 并继续走完本步剩余位移，保留自身槽位、标记量 $W$ 和扰动权重 $w$。这类端面反射与域内背景场 $b(z)=1+\mathrm{CURV}\,z^2$ 产生的磁镜力可以同时存在。`zero` 的初始波幅为零，适合检验背景在镜场和反射下是否保持零扰动。

### 吸收与平衡入流

[开放输入卡](../src/chorus.cxx)要求 `NH>0`。每步先推进域内标记，再补入新标记。

1. 出射标记只沿到达端面之前的轨迹沉积电流。随后记录出射端、来源与权重，清空槽位并放回空闲列表。构建时，[开放推进脚本](../scripts/open_1d.py)将[分段沉积模板](../src/zstreak.inc)中的反射分支替换为[吸收代码](../src/sink.inc)。
2. 每个启用的入口每步固定补入 **80 个标记**，与本步出射数无关。右端入流 $v_z<0$，左端入流 $v_z>0$。新标记从平衡分布入射，$\ell=0$、$w=0$，不会带回离域标记的扰动。右端出生步记为正，左端记为负，初始标记记为 0。
3. 令 $u=|v_z|$、$v_a=\mathrm{VPA}$、$v_p=\mathrm{VPE}$。入口按通量分布 $p(u)=u\exp[-u^2/(2v_a^2)]/v_a^2$ 抽样，步内过壁时间均匀。每端分为 10 个平行速度区间、2 个垂直速率区间、每组 4 个相差 $\pi/2$ 的回旋相位。随机数按入口和注入序号生成，见[粒子库](../src/pool.hpp)。

令 $b_e=b(L/2)$、$D_e=1+(v_p/v_a)^2(b_e-1)$。入口垂直速度各分量的标准差为 $v_p\sqrt{b_e/D_e}$。每个新标记代表的单位磁通粒子量为

$$
W_{\mathrm{in}}=\frac{\mathrm{NH}\,\mathrm{WPE}^2}{D_e}
\frac{v_a\Delta t}{80\sqrt{2\pi}}.
$$

因此 `HOT` 改变初始采样密度时，入口数仍是每步每端 80 个。**域内标记数可以增长，质量收支需用 $W$ 核对。** `reservoir.json` 记录 `W`、`lambda`、`n0` 和 `capacity`。容量为 $N_0+\lceil\mathrm{RESERVE}\,N_0\rceil$，$N_0=N_z\,\mathrm{HOT}$，要求 $0<\mathrm{RESERVE}\le1$。`open-smoke` 有 73,114 个预留槽位，200 步至多补入 32,000 个。把低 `HOT` 的短测直接延长，可能耗尽槽位。先检查 `boundary.csv` 的 `free` 变化，再调整容量和步数。

槽位会复用，开放组要求 `PS=TS=0`。追踪粒子时要同时检查槽号和出生步，见[输出格式](OUTPUT.md)中的 `ids.i32`、`orbits.f32`。

## 3. 波场和电流怎样处理

**端面与阻尼层。** [一维边界脚本](../scripts/local_1d.py)在周期网格复制横向磁场虚单元并合并接缝电流，非周期网格保留 VPIC 的局部吸收边界和半体积端点的电流修正。额外的阻尼层作用于横向电场、波磁场和冷电流。若层厚 $d=\mathrm{LAYER}>0$，每步在各自的节点或格心应用

$$
s(z)=\max\left(0,1-\frac{L/2-|z|}{d}\right),\qquad
g(z)=\exp[-\mathrm{SIGMA}\,\Delta t\,s(z)^3].
$$

`LAYER` 用物理长度表示，`SIGMA` 非负。`vpic-df` 允许 $0\le d<0.49L$，取 `LAYER=0` 或 `SIGMA=0` 可关闭附加阻尼，非周期端面的吸收条件仍在。开放组固定 `LAYER=20`，预设 `SIGMA=0.5`。吸收层的残余反射需另做敏感性检验。

**左端持续弱波。** [初始波生成器](../examples/whistler.py)在整个开放域装载频率 $0.30328825065\,\Omega_0$ 的正 $k$ 弱波，两端用正弦平方窗衰减。`INCOMING=1` 时，左侧层内把电场、波磁场和冷电流按 $gX+(1-g)X_{\mathrm{ref}}$ 松弛到各自时间层的同频参考波，右侧仍只阻尼。参考波将左端初始窗的宽度从 20 缩短至 4。`SIGMA=0` 会让 $1-g=0$，持续入射随之消失。`drive.par` 中间项为零，体电流驱动关闭。判断左侧是否开启持续入射请查 `run.json` 中的 `INCOMING` 或 `source.json` 的 `incoming_wave`。

**右侧热电流衰减。** `MASK_HOT=1` 时，热电流在方向投影前乘以

$$
M(z)=\sin\left[\frac{\pi}{2}\,\mathrm{clip}\left(\frac{L/2-z}{190},0,1\right)\right].
$$

这只调整热电子电流对场的贡献，粒子仍照常推进。预设右壁在 $z\simeq203.8$，所以从 $z\simeq13.8$ 开始衰减，范围远大于厚度 20 的阻尼层。比较右侧不同位置的热电流时，应保留该空间因子的信息。

**单向投影。** `vpic-chorus` 要求 `DIR_K=1`。它在更新场之前分别投影热、冷电流，在下一次粒子插值前投影横向场。按 $B_x+iB_y\propto e^{i(\omega t-kz)}$ 的约定，[投影器](../oneway/projector.hpp)保留负 FFT 频率索引，去掉直流和偶数长度的 Nyquist 模。B 用 $N_z$ 个格心，E 和 J 用 $N_z+1$ 个节点。此操作覆盖全域，不能用这组结果测量未经投影的双向波谱。

## 4. 运行与核对

从[仓库根目录](../README.md)执行，输出目录须尚未创建。用 `--dry-run` 先核对输入，启动器会清除继承的同名环境变量。开放组的入射波、热电流衰减、探针与作用量筛选依赖基准参数，保留 `NZ`、`DZ`、`DT`、`WPE`、`CURV` 和 `LAYER` 的预设值。

```bash
python3 examples/run.py --case right2 --dry-run
python3 examples/run.py --case steady2 --dry-run
python3 examples/run.py --case open-smoke --backend cpu --out runs/bc-check
python3 tools/read_run.py runs/bc-check
```

完成 200 步后，`boundary.csv` 末行应有 `in_R=in_L=16000`。检查 `live = n0 + in_R + in_L - lost_R - lost_L`、`live + free = capacity`，以及 `err` 的绝对值不超过初始质量的 $10^{-8}$。`err` 是域内质量变化扣除累计净流入后的残差。以上检查由[读取工具](../tools/read_run.py)执行。

如需重建安培方程中实际使用的热电流，`currents.f32` 已包含 $b(z)$ 和启用时的 $M(z)$，还需补齐最右节点并做正 $k$ 投影。冷电流自第一步起已投影。下面的例子取末个已保存的电流帧。

```bash
python3 - <<'PY'
import numpy as np
from tools.read_run import Run

r = Run("runs/bc-check")
J = np.vstack([r.currents[-1], r.endnode[-1]])
Jh = J[:, 0].astype(float) + 1j * J[:, 1].astype(float)
spec = np.fft.fft(Jh)
spec[:len(spec)//2 + 1] = 0
Jh_used = np.fft.ifft(spec)
print("t Ω₀ =", r.t_j[-1], "节点数 =", len(Jh_used))
print("投影后热电流的峰值 =", abs(Jh_used).max())
PY
```

按预设应得到 $t\Omega_0=7.98$ 和 6,529 个节点。完整对照命令和规模见[算例教程](EXAMPLES.md)。涉及权重更新和电流沉积时，可对照 [δf 模块](DELTAF.md)。
