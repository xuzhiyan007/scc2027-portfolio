#!/bin/bash
set -eo pipefail
BASE=/opt/OpenFOAM-experiments
trap 'rc=$?; printf "%s\n" "$rc" > "$BASE/openfoam-build.exit"' EXIT
printf 'running\n' > "$BASE/openfoam-build.exit"
test "$(cat "$BASE/dependencies.exit")" = 0
test "$(cat "$BASE/downloads.exit")" = 0
source "$BASE/env.sh"
export FOAM_MODULE_PREFIX=false
cd "$WM_PROJECT_DIR"
date -Is
printf 'OPTIONS=%s MPI=%s\n' "$WM_OPTIONS" "$WM_MPLIB"
./wmake/src/Allmake
if [ "${1:-}" != --applications-only ]; then
    python3 "$BASE/scripts/prepare_library_build.py"
    export WM_NCOMPPROCS=8
    # Prevent the upstream parser from re-executing src/Allwmake via wmake -all.
    "$BASE/scripts/Allwmake-motorBike-libraries" -no-recursion
fi
wmake -j8 -s "$WM_PROJECT_DIR/src/atmosphericModels"
# Build the applications needed for this case. Unused modules and other
# physics solvers can be added later without rebuilding completed libraries.
for app in simpleFoam snappyHexMesh blockMesh surfaceFeatureExtract \
    decomposePar topoSet patchSummary potentialFoam checkMesh \
    reconstructPar reconstructParMesh foamDictionary foamListTimes; do
    appdir=$(find "$WM_PROJECT_DIR/applications" -type d -name "$app" | head -1)
    test -f "$appdir/Make/files"
    if [ -x "$appdir/Allwmake" ]; then
        "$appdir/Allwmake" -j8 -s
    else
        wmake -j8 -s "$appdir"
    fi
done
source "$BASE/env.sh"
foamInstallationTest > "$BASE/logs/installation-test.log" 2>&1
for app in simpleFoam snappyHexMesh blockMesh surfaceFeatureExtract \
    decomposePar topoSet patchSummary potentialFoam checkMesh \
    reconstructPar reconstructParMesh foamDictionary; do
    command -v "$app"
    "$app" -help > "$BASE/logs/help-$app.txt" 2>&1
done
printf '%s\n' "$WM_PROJECT_VERSION" > "$BASE/metadata/openfoam-version.txt"
ldd "$(command -v simpleFoam)" > "$BASE/metadata/simpleFoam-ldd.txt"
date -Is
