#!/bin/bash
set -euo pipefail
BASE=/opt/OpenFOAM-experiments
cd "$BASE/downloads"
trap 'rc=$?; printf "%s\n" "$rc" > "$BASE/downloads.exit"' EXIT
date -Is
curl -fL --connect-timeout 20 --max-time 900 --retry 2 --speed-limit 20000 \
  --speed-time 60 -o OpenFOAM-v2412.tgz \
  https://dl.openfoam.com/source/v2412/OpenFOAM-v2412.tgz
printf '9c15c28b30ae86cc47837a8110d8e601  OpenFOAM-v2412.tgz\n' | md5sum -c -
curl -fL --connect-timeout 20 --max-time 180 --retry 2 \
  -o mpiP-v3.6.0.tar.gz https://codeload.github.com/LLNL/mpiP/tar.gz/refs/tags/v3.6.0
sha256sum OpenFOAM-v2412.tgz mpiP-v3.6.0.tar.gz > "$BASE/metadata/source-sha256.txt"
mkdir -p /opt/OpenFOAM /opt/mpiP
tar -xzf OpenFOAM-v2412.tgz -C /opt/OpenFOAM
tar -xzf mpiP-v3.6.0.tar.gz -C /opt/mpiP
date -Is
