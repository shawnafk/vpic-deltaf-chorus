# 编译与安装

从仓库根目录运行命令。[build.sh](../build.sh) 在 `build/cpu/` 或 `build/gpu/` 内准备依赖和生成文件，每种后端各生成 `vpic-df`、`vpic-chorus` 两个程序。只需要一套后端即可开始。

## 1　环境

- 通用工具为 Bash、Git、CMake、支持 C++17 的编译器和带开发头文件的 MPI。建议 CMake 3.22 或更新版本，Python 3.10 或更新版本。即使只启动一个进程，上游 VPIC 仍链接 MPI。
- CPU 后端需要 OpenMP 和双精度 FFTW3。CUDA 后端需要 CUDA Toolkit、cuFFT 和与工具链配套的主机编译器。
- [requirements.txt](../requirements.txt) 中 NumPy 用于开放初态和数据读取，Matplotlib 用于绘图，SciPy 用于色散求根及相空间分析。`--list` 和 `--dry-run` 只用 Python 标准库。

### Linux CPU

以提供以下软件包的 Debian 或 Ubuntu 环境为例。若依赖已安装，可跳过第一组命令。

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake libopenmpi-dev openmpi-bin \
    libfftw3-dev python3 python3-venv python3-pip
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
JOBS=4 ./build.sh cpu
python3 tests/regression.py --threads 4
```

### macOS CPU

可用 Apple Clang、Homebrew 的 Open MPI 和 libomp。FFTW 可来自 Homebrew，或来自已有的同架构安装。先准备有效的 C++ 编译器和 Python 环境。

```bash
brew install cmake open-mpi libomp fftw python
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

omp_root="$(brew --prefix libomp)"
export FFTW_ROOT="$(brew --prefix fftw)"
CXX=/usr/bin/c++ ./build.sh cpu \
  -DMPI_CXX_COMPILER="$(brew --prefix open-mpi)/bin/mpicxx" \
  -DOpenMP_CXX_FLAGS="-Xclang -fopenmp" \
  -DOpenMP_CXX_INCLUDE_DIR="$omp_root/include" \
  -DOpenMP_CXX_LIB_NAMES=libomp \
  -DOpenMP_libomp_LIBRARY="$omp_root/lib/libomp.dylib"

python3 tests/regression.py --threads 4
```

若使用已安装的 FFTW，将 `FFTW_ROOT` 指向有 `include/fftw3.h` 和 `lib/libfftw3.*` 的前缀。请确认 `python3 -c 'import numpy, scipy, matplotlib'` 与运行算例使用同一个解释器。也可设置 `PYTHON` 指定构建脚本调用的 Python，运行和分析时仍需用对应的解释器。

### NVIDIA GPU

在有 CUDA 的 Linux 主机上运行。例子使用计算能力 8.9，按实际 GPU 修改 `CUDA_ARCH`。脚本支持的架构值为 `70 75 80 86 89 90`，还需核对本机工具链是否支持所选架构。

```bash
CUDA_HOME=/usr/local/cuda CUDA_ARCH=89 JOBS=4 ./build.sh gpu
python3 tests/regression.py --backend gpu
python3 examples/run.py --backend gpu --case open-smoke --out runs/gpu-open
python3 tools/read_run.py runs/gpu-open
```

构建使用 Kokkos 的 `nvcc_wrapper`，投影器链接 cuFFT。GPU 运行时 `--threads` 保持默认值 1。CPU 与 GPU 的数组布局相同，数值比较方法见 [输出说明](OUTPUT.md)。本次验证使用 macOS CPU，CUDA 路径尚未在这套整理后的源码上实机验证。

## 2　依赖版本与离线构建

[sources.sh](../scripts/sources.sh) 默认按固定提交拉取 VPIC 及其 Kokkos 子模块，并检查 Kokkos 版本。版本和许可信息见 [第三方说明](../THIRD_PARTY.md)。源码树只在构建目录中修改。生成后的推进器和边界代码在 `build/<backend>/cmake/generated-df/`，下次构建会重新生成。

在联网机器上可从已有的 Git 仓库制作离线包。示例假设本地路径分别为 `/path/to/vpic-kokkos` 与 `/path/to/kokkos`，并且仓库包含相应提交。保留 `git archive` 写出的提交标记和下面的目录层级。

```bash
mkdir -p archives
git -C /path/to/vpic-kokkos archive --format=tar.gz \
  d19e3c4998f36150ee1f793cebb4aa4c8249871f > archives/vpic.tar.gz
git -C /path/to/kokkos archive --format=tar.gz --prefix=kokkos/ \
  62d2b6c879b74b6ae7bd06eb3e5e80139c4708e6 > archives/kokkos.tgz
```

在已有编译依赖的离线机器上，将这两个文件放在同一目录，首次构建时传入它的绝对路径。macOS 仍要附加前述 OpenMP 参数。

```bash
VPIC_ARCHIVES="$PWD/archives" ./build.sh cpu
```

离线检查读取压缩包内的 Git 提交标记。使用自己生成或来自可信来源的归档。首次构建后，脚本会复用该后端已有的上游副本。

## 3　常见问题

| 现象 | 处理 |
|---|---|
| `CPU build needs a working OpenMP C++ compiler` | 检查 OpenMP 头文件和库路径。macOS 使用上面的 Apple Clang 参数 |
| `FFTW_INCLUDE_DIR` 或 `FFTW_LIBRARY` 找不到 | 安装开发包或设置 `FFTW_ROOT`，库名需为双精度 `fftw3` |
| `Missing executable` | 先编译所选后端，核对 `build/cpu/` 或 `build/gpu/` 下的程序 |
| `Stale dependencies`、修改编译器后仍使用旧路径 | 先将对应 `build/cpu` 或 `build/gpu` 移到一个新的备份位置，再重建。更改 `prepare_mirror.py` 后也建议使用干净的构建目录 |
| `Single rank only` | 直接通过 `examples/run.py` 启动。不要用多进程 `mpirun` 分区 |
| `Output path already exists` | 另选 `--out`，检查原目录的 `run.log` 和 `finished` |
| `open-boundary pool exhausted` | 核对 `HOT`、`RESERVE`、`STEPS` 和 `boundary.csv` 中的 `free`，见 [边界指南](BOUNDARIES.md) |

使用 `JOBS` 设置并行编译任务数，默认 4。模拟时的 CPU 线程数单独用 `--threads` 设置。进一步的计算命令见 [算例教程](EXAMPLES.md)。
