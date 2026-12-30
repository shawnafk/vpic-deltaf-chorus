# δf 热电子模块

热电子沿包含波动的轨道运动，只有偏离平衡分布的部分向横向场提供电流。读粒子文件时，首先区分最后两列 **标记代表的粒子量 $W$** 和 **扰动权重 $w$**。计算电子扰动电流要用带符号的 $-Ww$。

| 任务 | 代码入口 |
|---|---|
| 查看状态变量、权重源项和符号 | [deltaf.hpp](../src/deltaf.hpp) 的 `State`、`source`、`signed_weight` |
| 核查初始分布、场和电流更新 | [deltaf.cxx](../src/deltaf.cxx) 用于周期盒或镜面反射，[chorus.cxx](../src/chorus.cxx) 用于开放算例 |
| 检查速度半步回退、镜场与权重推进 | [prepare_mirror.py](../scripts/prepare_mirror.py) 和 [particle.py](../scripts/particle.py) |
| 检查电流沉积和粒子离域 | [local_1d.py](../scripts/local_1d.py)、[open_1d.py](../scripts/open_1d.py)、[zstreak.inc](../src/zstreak.inc)、[sink.inc](../src/sink.inc) |

## 1　模型与单位

网格为 $1\times1\times N_z$，沿 $z$ 变化，热电子保留三个速度分量。离子提供固定中和背景，冷电子采用线性流体响应。场求解器只保留横向波场，$E_z=J_z=0$，热电子的 $v_z$ 仍参与运动和波粒相互作用。

程序取 $c=|q_e|=m_e=\epsilon_0=\Omega_0=1$，电子电荷为 $-1$。$\Omega_0$ 是赤道电子回旋角频率的绝对值。时间、长度、速度、磁场和电场单位依次为 $1/\Omega_0$、$c/\Omega_0$、$c$、$B_0$ 和 $cB_0$。外加镜场强度 $b(z)=1+a z^2$，其中 $a$ 取自 `CURV`。下文 $B_x,B_y$ 专指横向波动。

忽略边界处理和单向投影时，场与冷电流的更新对应

$$
\begin{aligned}
\partial_t\mathbf B_\perp &=-\nabla\times\mathbf E_\perp,\\
\partial_t\mathbf E_\perp &=\nabla\times\mathbf B_\perp-\mathbf J_h-\mathbf J_c,\\
\partial_t\mathbf J_c &=\omega_{pe}^2\mathbf E_\perp+b\,\hat{\mathbf z}\times\mathbf J_c .
\end{aligned}
$$

这里 $\omega_{pe}$ 取自 `WPE`，对应冷电子。用 $\eta$ 表示 `NH`，即赤道处热、冷电子密度比。

热电子在背景镜场和横波中的连续轨道方程为

$$
\begin{aligned}
\dot z &= v_z,\\
\dot{\mathbf v} &=
  -\mathbf E_\perp-\mathbf v\times(b\hat{\mathbf z}+\mathbf B_\perp)
  +\frac{b'(z)}{2b(z)}(v_zv_x,\,v_zv_y,\,-v_x^2-v_y^2).
\end{aligned}
$$

最后一项描述镜力以及平行与垂直运动间的能量交换。[独立轨道检查](../tests/test_orbit.py) 用这组方程积分给定波场下的轨道，并与下面的权重源项比较。该测试不调用编译后的推进器。

## 2　如何加载平衡标记

令 $s_\parallel$ 和 $s_\perp$ 分别为 `VPA` 和 `VPE`。后者是赤道处**单个垂直速度分量**的标准差。定义

$$
A=\frac{s_\perp^2}{s_\parallel^2},\qquad
D(z)=1+A[b(z)-1],\qquad
\alpha=\frac{1}{s_\parallel^2}-\frac{1}{s_\perp^2}.
$$

用动能 $\mathcal E=(v_x^2+v_y^2+v_z^2)/2$ 与磁矩 $\mu=(v_x^2+v_y^2)/(2b)$ 表示，代码中采样的平衡分布满足

$$
f_0 \propto \exp\!\left(-\frac{\mathcal E}{s_\parallel^2}+\alpha\mu\right).
$$

每格分成 $H$ 个等宽子区间，$H$ 即 `HOT`。每个子区间均匀抽取一个位置，用 [loading.hpp](../src/loading.hpp) 的高斯采样器生成三个零均值速度分量。其标准差和初始标记量为

$$
\sigma_z=s_\parallel,\qquad
\sigma_x=\sigma_y=s_\perp\sqrt{\frac{b}{D}},\qquad
W=\frac{\eta\,\omega_{pe}^2\,\Delta z}{H D}.
$$

$W$ 是单位磁通对应的粒子量，保存在 VPIC 的 `particle_var::w` 槽中，标记存活期间保持不变。求体密度或体电流时还需乘局地 $b$。例如初始热密度的连续表达式为 $\eta\,\omega_{pe}^2 b/D$。开放算例将初始采样的 $z,v_z$ 同时翻转，后续入流按端面通量另设 $W$，具体数值写入 `reservoir.json`。

## 3　从对数比得到扰动权重

设 $f=f_0+\delta f$。无碰撞时沿粒子特征线 $f$ 保持不变。程序在每个粒子槽旁用双精度数组 `ell` 保存对数比

$$
\ell=\ln\frac{f_0}{f},\qquad
w=\frac{\delta f}{f}=1-\exp(\ell)=-\operatorname{expm1}(\ell).
$$

初始和新入射标记均取 $\ell=0$。用 `expm1` 可减小弱波阶段相近数相减的精度损失。$w$ 上界为 1，允许出现小于 $-1$ 的值。若要计算相空间箱中的 $\delta f/f_0$，应使用 $\sum Ww / \sum W(1-w)$，两项施加相同的空间或坐标变换权重。低采样或分母接近零的箱应排除。

在本模型的连续轨道方程中，单独的背景镜场保持 $\mathcal E$ 和 $\mu$ 各自不变。将 $\ln f_0$ 沿轨道求导，只保留波动引起的变化，得到 [source](../src/deltaf.hpp) 的实现

$$
\frac{d\ell}{dt}=
\left(\frac{1}{s_\parallel^2}-\frac{\alpha}{b}\right)(v_xE_x+v_yE_y)
-\frac{\alpha}{b}v_z(v_yB_x-v_xB_y).
$$

这给出两个直接检查。没有波场时源项逐步为零，即使标记在镜场中运动也不会产生扰动权重。当 $s_\parallel=s_\perp$ 时，$\alpha=0$，仅剩电场做功项。轨道的离散误差仍需通过步长收敛性检查。

## 4　一个时间步内发生什么

1. **初始对齐。** 热标记在 $t=0$ 采样，VPIC 将速度回退半步，$\ell$ 保留零时刻的值。场和位置在整步，速度及冷电流在前半步。
2. **速度与权重。** 用整步位置处的场对速度做两次半步电场加速，中间用非相对论 Boris 旋转计入波磁场、外加磁场和镜力修正。源项用旋转及加速前后的完整速度平均值，磁扰动取加入镜场修正前的 $B_x,B_y$。全局第一次推进用 $\Delta t/2$ 积分 $\ell$，之后每次用 $\Delta t$。
3. **漂移与电流。** 用更新后的半步速度和 $w$ 沿轨迹沉积。`vpic-df` 使用 VPIC 的格内与跨格路径，两条路径都乘上 $w$。`vpic-chorus` 将漂移按穿格位置分段，逐段按时间占比和中点线性形函数分配到左右节点，出界时只沉积到墙面。入流在本次漂移结束后补入。
4. **合并与投影。** 合并节点电流并乘节点 $b$，开放组可额外乘右端热电流衰减系数。冷电流用隐式中点法从前半步推进到后半步。开放组在安培更新前对冷热电流分别做[正波数投影](../oneway/projector.hpp)。诊断保留投影前的热电流与投影后的冷电流。
5. **更新场。** 按磁场半步、电场整步、场边界处理、磁场半步的顺序推进。开放组再投影场并准备下一步插值。第 $n$ 步存盘的场在 $n\Delta t$，电流在 $(n-1/2)\Delta t$。初始帧还没有热电流沉积。

两个后端共用同一份 Kokkos 推进逻辑。编译后可在 `build/<backend>/cmake/generated-df/` 中对照 `local_push.cc` 和 `open_push.cc`。修改实现时应编辑生成脚本或源文件，重新运行 [build.sh](../build.sh)。

## 5　核查沉积与模型限制

运行[算例教程](EXAMPLES.md)中的 `smoke` 后，在仓库根目录执行下列代码。均匀周期盒中节点形函数之和为 1，因此全域热电流积分应与同一半步的粒子矩相符。两侧分别进行浮点累加，允许小幅舍入差异。

```python
import numpy as np
from tools.read_run import Run

r = Run("runs/cpu-smoke")
n = 100
p = r.hot(n).astype(np.float64)  # z, vx, vy, vz, W, w
particle = -((p[:, 4] * p[:, 5])[:, None] * p[:, 1:3]).sum(axis=0)
frame = n // r.config["fstride"]
grid = r.config["dz"] * r.currents[frame, :, :2].sum(axis=0, dtype=np.float64)
print("particle", particle, "grid", grid)
np.testing.assert_allclose(grid, particle, rtol=1e-4, atol=1e-14)
```

- `zero` 使用零种子和非均匀镜场。检查波场、电流和 `w_rms` 始终为零。
- `cold` 取 `NH=0`，使 $W=0$。热电流应为零，测试标记仍可随波场获得非零 $w$。
- 开放组会吸收标记、补充入流并复用槽位。上述周期盒积分检查不能直接用于此类算例。应检查 [boundary.csv 和轨迹标签](OUTPUT.md)，跟踪时同时匹配槽号与出生步。

本模块限单 MPI 进程、单热电子物种、无碰撞、禁用粒子排序。速度槽存 $v/c$，没有相对论因子或光速截断，需评估高能尾部对结论的影响。单向投影限制了波谱方向。研究反向传播、纵向静电模、离子动力学或相对论效应时，需要相应扩展模型。
