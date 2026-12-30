#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    cpu|gpu) backend=$1; shift ;;
    *) echo "Usage: ./build.sh cpu|gpu [additional CMake configuration flags ...]" >&2;exit 2;;
esac
root=$PWD
out="$root/build/$backend"
src="$out/upstream"
work="$out/cmake"
gen="$work/generated-df"
mkdir -p "$gen"
bash scripts/sources.sh "$src"
py=${PYTHON:-python3}
"$py" -B scripts/prepare_mirror.py "$src"
spa="$src/src/species_advance/standard"
"$py" -B scripts/particle.py "$spa/advance_p.cc" "$gen/advance_df.cc" "$spa/uncenter_p.cc" "$gen/uncenter_nr.cc"
"$py" -B scripts/local_1d.py "$src/src" "$gen"
"$py" -B scripts/open_1d.py "$gen"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.10
        -DVPIC_ENABLE_AUTO_TUNING=OFF -DBUILD_INTERNAL_KOKKOS=ON -DBUILD_SHARED_LIBS=OFF
        "-DDELTAF_ROOT=$root" "-DDELTAF_BIN=$out")
if [[ "$backend" == gpu ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export PATH="$CUDA_HOME/bin:$PATH"
    export CXX="$src/kokkos/bin/nvcc_wrapper"
    cuda_arch=${CUDA_ARCH:-89}
    case "$cuda_arch" in
      70) arch=VOLTA70;;75) arch=TURING75;;80|86) arch=AMPERE$cuda_arch;;
      89) arch=ADA89;;90) arch=HOPPER90;;
      *) echo "Choose CUDA_ARCH from 70 75 80 86 89 90" >&2;exit 2;;
    esac
    flags=(-DENABLE_KOKKOS_CUDA=ON -DENABLE_KOKKOS_OPENMP=OFF "-DKokkos_ARCH_$arch=ON"
           "-DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME" "-DCUDAToolkit_ROOT=$CUDA_HOME"
           "-DCMAKE_CXX_FLAGS=-rdynamic -arch=sm_$cuda_arch")
else
    flags=(-DENABLE_KOKKOS_CUDA=OFF -DENABLE_KOKKOS_OPENMP=ON -DKokkos_ENABLE_OPENMP=ON)
fi
cmake -S "$src" -B "$work" "${common[@]}" "${flags[@]}" "$@"
cmake --build "$work" --parallel "${JOBS:-4}" --target vpic-df vpic-chorus
echo "Built $out/vpic-df and $out/vpic-chorus"
