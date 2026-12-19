#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
BASE=/opt/OpenFOAM-experiments
mkdir -p "$BASE"/{logs,metadata,scripts,downloads}
trap 'rc=$?; printf "%s\n" "$rc" > "$BASE/dependencies.exit"' EXIT
date -Is
apt-get update
apt-get install -y --no-install-recommends build-essential flex libfl-dev bison cmake \
  zlib1g-dev libscotch-dev libptscotch-dev libopenmpi-dev openmpi-bin \
  libreadline-dev libncurses-dev libfftw3-dev libboost-system-dev \
  libboost-thread-dev libunwind-dev binutils-dev libiberty-dev \
  autoconf automake libtool python3-dev gfortran time pkg-config
dpkg-query -W > "$BASE/metadata/packages.tsv"
lscpu > "$BASE/metadata/lscpu.txt"
lscpu -e > "$BASE/metadata/cpu-topology.txt"
free -b > "$BASE/metadata/memory.txt"
uname -a > "$BASE/metadata/kernel.txt"
mpirun --version > "$BASE/metadata/openmpi.txt"
gcc --version > "$BASE/metadata/gcc.txt"
date -Is
