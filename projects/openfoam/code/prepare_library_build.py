"""Derive a case-scoped library build; keep upstream C++ and build flags intact."""
from pathlib import Path
import difflib

base = Path('/opt/OpenFOAM-experiments')
source = Path('/opt/OpenFOAM/OpenFOAM-v2412/src/Allwmake')
skip = {
    'wmake $targetType waveModels',
    'wmake $targetType engine',
    'wmake $targetType thermoTools',
    'regionModels/Allwmake $targetType $*',
    'wmake $targetType faOptions',
    'wmake $targetType regionFaModels',
    'lagrangian/Allwmake $targetType $*',
    'wmake $targetType functionObjects/lagrangian',
    'wmake $targetType lumpedPointMotion',
    'wmake $targetType sixDoFRigidBodyMotion',
    'wmake $targetType sixDoFRigidBodyState',
    'wmake $targetType rigidBodyDynamics',
    'wmake $targetType rigidBodyMeshMotion',
    'wmake $targetType optimisation/adjointOptimisation/adjoint',
    'dynamicFaMesh/Allwmake $targetType $*',
}
old = source.read_text()
new = old.replace('cd "${0%/*}" || exit', 'cd "$WM_PROJECT_DIR/src" || exit', 1)
found = set()
lines = []
for line in new.splitlines(keepends=True):
    if line.strip() in skip:
        found.add(line.strip())
        lines.append('# Excluded from motorBike build: '+line)
    else:
        lines.append(line)
if found != skip:
    raise SystemExit(f'Unexpected upstream build layout: missing {skip-found}')
new = ''.join(lines)
target = base/'scripts/Allwmake-motorBike-libraries'
target.write_text(new)
target.chmod(0o755)
(base/'metadata/library-build.diff').write_text(''.join(difflib.unified_diff(
    old.splitlines(keepends=True), new.splitlines(keepends=True),
    fromfile=str(source), tofile=str(target))))
