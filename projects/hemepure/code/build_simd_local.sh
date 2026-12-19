#!/usr/bin/env bash
# Build the four SIMD configurations of HemePure on the local WSL2 machine.
# A: SSE3=ON  AVX2=ON   (baseline, identical options to the cloud A build)
# B: SSE3=OFF AVX2=OFF  (no explicit intrinsic switches)
# C: SSE3=ON  AVX2=OFF  (SSE3 only)
# D: SSE3=OFF AVX2=ON   (AVX2 only - the controlled pair for the SSE3-vs-AVX2 question)
set -euo pipefail
base=$HOME/heme-simd
src=$base/source/src   # HemePure's top-level CMakeLists.txt lives in src/
build_variant() {
    local variant=$1 sse3=$2 avx2=$3 dir=$4
    local bdir=$base/build-$dir
    cmake -S "$src" -B "$bdir" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_PREFIX_PATH="$src/dep/install" -DPARMETIS_DIR="$src/dep/install" -DMETIS_DIR="$src/dep/install" \
      -DHEMELB_USE_SSE3="$sse3" -DHEMELB_USE_AVX2="$avx2" -DHEMELB_USE_AVX512=OFF \
      -DHEMELB_READING_GROUP_SIZE=1 -DHEMELB_USE_MPI_WIN=OFF -DHEMELB_USE_GMYPLUS=OFF \
      -DHEMELB_USE_VELOCITY_WEIGHTS_FILE=OFF -DHEMELB_OUTLET_BOUNDARY=LADDIOLET \
      -DHEMELB_WALL_OUTLET_BOUNDARY=LADDIOLETBFL \
      > "$bdir.configure.log" 2>&1 || { cat "$bdir.configure.log"; return 1; }
    cmake --build "$bdir" -j12 >> "$bdir.configure.log" 2>&1
    printf 'VARIANT_READY %s sse3=%s avx2=%s -> %s\n' "$variant" "$sse3" "$avx2" "$bdir/hemepure"
}
mkdir -p "$base"
build_variant A ON  ON  baseline
build_variant B OFF OFF no-intrinsics
build_variant C ON  OFF sse3-only
build_variant D OFF ON  avx2-only
printf 'ALL_LOCAL_BUILDS_READY\n'
