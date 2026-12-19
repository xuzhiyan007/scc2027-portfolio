"""Package compact evidence; leave complete mesh and solution fields on the server."""
from pathlib import Path
import shutil
import tarfile

base = Path('/opt/OpenFOAM-experiments')
run = base/'runs/motorBike-20261027'
shutil.copy2('/root/.OpenFOAM/2412/config.sh/scotch', base/'metadata/config-scotch.sh')
paths = [base/'metadata', base/'scripts', base/'env.sh', base/'results',
         base/'experiment-status.json', run/'evidence', run/'input-sha256.json',
         run/'binary-sha256.json', run/'decomposition.diff', run/'prepared/system',
         run/'prepared/0.orig', run/'prepared/constant', run/'prepared/Allrun']
paths += [p for p in (run/'mesh-quality-review.json', run/'previous-failure-status.json') if p.exists()]
paths += list((run/'prepared').glob('log.*'))
paths += [p for p in (base/'logs').glob('*.log') if p.name != 'experiment-driver.log']
target = base/'OpenFOAM-motorBike-evidence-20261027.tar.gz'
with tarfile.open(target, 'w:gz') as archive:
    for path in paths:
        archive.add(path, arcname=str(path.relative_to(base)), recursive=True)
print(target, target.stat().st_size, flush=True)
