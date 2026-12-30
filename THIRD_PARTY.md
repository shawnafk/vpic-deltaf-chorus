# 第三方源码与引用

构建使用以下固定版本。仓库中的 [下载脚本](scripts/sources.sh) 会单独获取它们，完整上游工作树和编译产物留在本地。

| 组件 | Git 提交 | 用途和原始声明 |
|---|---|---|
| [LANL VPIC-Kokkos](https://github.com/lanl/vpic-kokkos/tree/d19e3c4998f36150ee1f793cebb4aa4c8249871f) | `d19e3c4998f36150ee1f793cebb4aa4c8249871f` | 粒子推进、插值、场求解及框架。[版权声明和 BSD-3 条款](licenses/VPIC.md) |
| [Kokkos](https://github.com/kokkos/kokkos/tree/62d2b6c879b74b6ae7bd06eb3e5e80139c4708e6) | `62d2b6c879b74b6ae7bd06eb3e5e80139c4708e6` | CPU OpenMP 和 CUDA 并行执行。[Apache-2.0 与 LLVM 例外条款](licenses/Kokkos.txt) |

[prepare_mirror.py](scripts/prepare_mirror.py) 在构建副本中加入镜场修正，并适配 Kokkos 的 CUDA 内存预取接口。[particle.py](scripts/particle.py)、[local_1d.py](scripts/local_1d.py) 和 [open_1d.py](scripts/open_1d.py) 从 VPIC 模板生成非相对论 δf 推进、单进程边界和单向场更新代码。修改仅适用于本仓库的输入卡。

使用 VPIC 开展研究时，请参阅[上游列出的论文和引用信息](https://github.com/lanl/vpic-kokkos/blob/d19e3c4998f36150ee1f793cebb4aa4c8249871f/README.md#attribution)，并记录运行所用的仓库提交、算例参数和后端。机器上另外安装的 MPI、OpenMP、FFTW、CUDA 和 Python 软件包分别保留各自的许可。

上列许可仅说明相应上游组件的条款。本仓库新增代码和说明尚未指定独立的发行许可。
