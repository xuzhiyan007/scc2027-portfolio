#!/bin/bash
set -eo pipefail
BASE=/opt/OpenFOAM-experiments
trap 'rc=$?; printf "%s\n" "$rc" > "$BASE/mpip-build.exit"' EXIT
test "$(cat "$BASE/dependencies.exit")" = 0
test "$(cat "$BASE/downloads.exit")" = 0
cd /opt/mpiP/mpiP-3.6.0
date -Is
./configure --prefix=/opt/mpiP/3.6.0 CC=mpicc CXX=mpicxx F77=mpif77
make -j4
make install
mkdir -p "$BASE/mpi-smoke"
cd "$BASE/mpi-smoke"
mpicc -O2 -g "$BASE/scripts/mpi_smoke.c" -o mpi_smoke
mpirun --allow-run-as-root --bind-to core --map-by core -np 4 \
    env LD_PRELOAD=/opt/mpiP/3.6.0/lib/libmpiP.so MPIP='-k 1 -t 0' ./mpi_smoke
date -Is
