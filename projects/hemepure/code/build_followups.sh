#!/usr/bin/env bash
set -euo pipefail
base=/opt/HemePure
for variant in B C; do
    if [[ "$variant" == B ]]; then sse3=OFF; directory=no-intrinsics; else sse3=ON; directory=sse3-only; fi
    cmake -S "$base/src" -B "$base/build/$directory" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_PREFIX_PATH="$base/dep/install" -DPARMETIS_DIR="$base/dep/install" -DMETIS_DIR="$base/dep/install" \
      -DHEMELB_USE_SSE3="$sse3" -DHEMELB_USE_AVX2=OFF -DHEMELB_USE_AVX512=OFF \
      -DHEMELB_READING_GROUP_SIZE=1 -DHEMELB_USE_MPI_WIN=OFF -DHEMELB_USE_GMYPLUS=OFF \
      -DHEMELB_USE_VELOCITY_WEIGHTS_FILE=OFF -DHEMELB_OUTLET_BOUNDARY=LADDIOLET \
      -DHEMELB_WALL_OUTLET_BOUNDARY=LADDIOLETBFL
    cmake --build "$base/build/$directory" -j4
    printf '\nVARIANT_READY %s\n' "$variant"
done
printf '\nFOLLOWUP_BUILDS_READY\n'
