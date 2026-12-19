#!/bin/bash
set -eo pipefail
BASE=/opt/OpenFOAM-experiments
BUILD_PID=${1:?provide the build process PID}
printf '%s Waiting for build process %s\n' "$(date -Is)" "$BUILD_PID"
while kill -0 "$BUILD_PID" 2>/dev/null; do sleep 10; done
if [ "$(cat "$BASE/openfoam-build.exit")" != 0 ]; then
    printf '%s Build failed; experiments will not start.\n' "$(date -Is)"
    exit 1
fi
source "$BASE/env.sh"
# Complete the system Scotch adapters after the main library build.
"$WM_PROJECT_DIR/src/parallel/decompose/Allwmake" -j4 -s
test -f "$FOAM_LIBBIN/libscotchDecomp.so"
# The official installation checker uses icoFoam as its default probe.
if ! command -v icoFoam >/dev/null; then
    wmake -j4 -s "$WM_PROJECT_DIR/applications/solvers/incompressible/icoFoam"
fi
foamInstallationTest > "$BASE/logs/installation-test.log" 2>&1
dpkg-query -W > "$BASE/metadata/packages.tsv"
sha256sum "$BASE/env.sh" /root/.OpenFOAM/2412/config.sh/scotch \
    > "$BASE/metadata/environment-sha256.txt"
python3 "$BASE/scripts/run_experiments.py" "${@:2}"
python3 "$BASE/scripts/summarize_results.py" \
    "$BASE/runs/motorBike-20261027/evidence" --output "$BASE/results"
python3 "$BASE/scripts/pack_evidence.py"
printf '0\n' > "$BASE/results.exit"
