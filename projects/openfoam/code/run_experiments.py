"""Prepare official motorBike, then run an unprofiled baseline and 3 MPI profiles."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

BASE = Path('/opt/OpenFOAM-experiments')
FOAM = Path('/opt/OpenFOAM/OpenFOAM-v2412')
SOURCE = FOAM/'tutorials/incompressible/simpleFoam/motorBike'
ENV = BASE/'env.sh'
RUN = BASE/'runs/motorBike-20261027'
SMOKE = BASE/'mpi-smoke-function'
state = {'created': dt.datetime.now().astimezone().isoformat(), 'runs': []}

def save(stage, **details):
    state.update(stage=stage, updated=dt.datetime.now().astimezone().isoformat(), **details)
    tmp = BASE/'experiment-status.json.tmp'
    tmp.write_text(json.dumps(state, indent=2), encoding='utf-8')
    tmp.replace(BASE/'experiment-status.json')
    print(state['updated'], stage, details, flush=True)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()

def capture(cmd, cwd, log):
    with Path(log).open('wb') as f:
        subprocess.run(['bash', '-c', f'source {ENV}; exec "$@"', 'openfoam-command',
                        *map(str, cmd)], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)

def parallel(app, *args):
    return ['mpirun', '--allow-run-as-root', '--bind-to', 'core', '--map-by', 'core',
            '--report-bindings', '-np', '4', app, '-parallel',
            '-decomposeParDict', 'system/decomposeParDict.4', *args]

def validate_mesh(mesh):
    basic = (mesh/'log.checkMesh').read_text(errors='replace')
    if 'Mesh OK.' in basic:
        return
    # The tutorial permits boundary skewness up to 20; the generic checker
    # flags faces above 4. Retain that warning and verify its exact scope.
    capture(parallel('checkMesh', '-constant', '-meshQuality'), mesh,
            mesh/'log.checkMesh.meshQuality')
    quality = (mesh/'log.checkMesh.meshQuality').read_text(errors='replace')
    checks = quality.split('Checking faces in error :')[-1].split('Failed ')[0]
    values = re.findall(r':\s*(\d+)\s*$', checks, re.M)
    if len(values) != 9 or any(int(v) for v in values):
        raise RuntimeError('Tutorial mesh quality criteria failed')
    if 'Failed 1 mesh checks.' not in basic:
        raise RuntimeError('Unexpected additional basic mesh failures')
    skew = re.search(r'Max skewness = ([\d.]+), (\d+) highly skew faces', basic)
    if not skew or float(skew[1]) >= 20:
        raise RuntimeError('Unexpected skewness warning')
    faces = []
    for rank in range(4):
        poly = mesh/f'processor{rank}/constant/polyMesh'
        data = (poly/'sets/skewFaces').read_text()
        ids = re.search(r'\n(\d+)\s*\(([^)]*)\)', data)
        labels = [int(v) for v in ids[2].split()]
        if len(labels) != int(ids[1]):
            raise RuntimeError('Invalid skew face set')
        boundary = (poly/'boundary').read_text()
        patches = []
        for name, body in re.findall(r'([^\s{};]+)\s*\{([^{}]*)\}', boundary):
            start = re.search(r'\bstartFace\s+(\d+)', body)
            count = re.search(r'\bnFaces\s+(\d+)', body)
            kind = re.search(r'\btype\s+(\w+)', body)
            if start and count and kind:
                patches.append((name, int(start[1]), int(count[1]), kind[1]))
        for label in labels:
            match = [p for p in patches if p[1] <= label < p[1]+p[2]]
            if len(match) != 1 or match[0][3].startswith('processor'):
                raise RuntimeError('Skew face is not a physical boundary face')
            faces.append({'rank': rank, 'face': label, 'patch': match[0][0]})
    if len(faces) != int(skew[2]):
        raise RuntimeError('Global skew face count mismatch')
    review = {'decision': 'continue_with_recorded_boundary_skewness_warning',
              'maximum_skewness': float(skew[1]), 'faces': faces,
              'tutorial_quality_failed_faces': 0,
              'reason': 'All flagged faces are physical boundary faces; all nine unchanged tutorial quality criteria pass.'}
    (RUN/'mesh-quality-review.json').write_text(json.dumps(review, indent=2))
    save('mesh_quality_reviewed', mesh_quality_review=review)

def read_profile(path):
    """Use complete count table; use direct function total times and check coverage."""
    mode = None
    totals, counts = {}, {}
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('@--- Aggregate Time'):
            mode = 'time'
        elif line.startswith('@--- Callsite Time statistics'):
            mode = 'count'
        elif line.startswith('@---'):
            mode = None
        p = line.split()
        if mode == 'time' and len(p) >= 6 and p[1].isdigit():
            totals[p[0]] = {'time_ms': float(p[2]), 'count': int(p[5]),
                             'mpi_percent': float(p[4])}
        elif mode == 'count' and len(p) >= 9 and p[1].isdigit() and p[2] == '*':
            counts[p[0]] = counts.get(p[0], 0) + int(p[3])
    if not counts:
        raise ValueError(f'No complete MPI count table in {path}')
    missing = set(counts)-set(totals)
    if missing:
        raise ValueError(f'Functions outside top-20 time table; extend parser: {missing}')
    for name, n in counts.items():
        if totals[name]['count'] != n:
            raise ValueError(f'Count mismatch {name}: {totals[name]} != {n}')
    return [{'function': 'MPI_'+name, 'count': counts[name],
             'mpi_time_seconds': value['time_ms']/1000,
             'mpi_percent': value['mpi_percent']} for name, value in totals.items()]

def main():
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for exitfile in ('dependencies.exit', 'downloads.exit', 'mpip-build.exit', 'openfoam-build.exit'):
        if (BASE/exitfile).read_text().strip() != '0':
            raise RuntimeError(f'Prerequisite failed: {exitfile}')
    smoke_reports = list(SMOKE.glob('*.mpiP'))
    smoke = {r['function']: r['count'] for r in read_profile(smoke_reports[-1])}
    expected = {'MPI_Allreduce': 40, 'MPI_Bcast': 20, 'MPI_Sendrecv': 12, 'MPI_Barrier': 4}
    if smoke != expected:
        raise ValueError(f'mpiP smoke counts {smoke} != {expected}')
    (BASE/'metadata/mpiP-count-validation.json').write_text(json.dumps(smoke, indent=2))
    mesh = RUN/'prepared'
    if '--resume-prepared' in sys.argv:
        if any((RUN/label).exists() for label in ('baseline', 'profile-1', 'profile-2', 'profile-3')):
            raise RuntimeError('Resume refused: solver case already exists')
        shutil.copy2(BASE/'experiment-status.json', RUN/'previous-failure-status.json')
        save('resuming_prepared_mesh', directory=str(RUN))
    else:
        RUN.mkdir(parents=True, exist_ok=False)
        save('preparing_case', directory=str(RUN))
        shutil.copytree(SOURCE, mesh, symlinks=True)
        (mesh/'constant/triSurface').mkdir(exist_ok=True)
        shutil.copy2(FOAM/'tutorials/resources/geometry/motorBike.obj.gz', mesh/'constant/triSurface')
        orig = mesh/'system/decomposeParDict.6'
        text = orig.read_text()
        text, n1 = re.subn(r'numberOfSubdomains\s+6\s*;', 'numberOfSubdomains 4;', text)
        text, n2 = re.subn(r'n\s+\(3\s+2\s+1\)\s*;', 'n           (2 2 1);', text)
        if (n1, n2) != (1, 1):
            raise ValueError('Unexpected upstream decomposition dictionary')
        (mesh/'system/decomposeParDict.4').write_text(text)
        with (RUN/'decomposition.diff').open('w') as out:
            subprocess.run(['diff', '-u', str(orig), str(mesh/'system/decomposeParDict.4')], stdout=out)
        manifests = {str(p.relative_to(mesh)): digest(p) for root in ('0.orig', 'constant', 'system')
                     for p in (mesh/root).rglob('*') if p.is_file()}
        (RUN/'input-sha256.json').write_text(json.dumps(manifests, indent=2))
        stages = [
            ('surfaceFeatureExtract', ['surfaceFeatureExtract']),
            ('blockMesh', ['blockMesh']),
            ('decomposePar', ['decomposePar', '-decomposeParDict', 'system/decomposeParDict.4']),
            ('snappyHexMesh', parallel('snappyHexMesh', '-overwrite')),
            ('topoSet', parallel('topoSet')),
        ]
        for name, cmd in stages:
            save('mesh_'+name)
            capture(cmd, mesh, mesh/('log.'+name))
        # Match the official Allrun: restore initial fields after the mesh is ready.
        capture(['bash', '-c', f'source {ENV}; source "$WM_PROJECT_DIR/bin/tools/RunFunctions"; '
                 'restore0Dir -processor'], mesh, mesh/'log.restore0Dir')
        for name, cmd in [('patchSummary', parallel('patchSummary')),
                          ('potentialFoam', parallel('potentialFoam', '-writephi')),
                          ('checkMesh', parallel('checkMesh', '-writeFields', '(nonOrthoAngle)', '-constant'))]:
            save('mesh_'+name)
            capture(cmd, mesh, mesh/('log.'+name))
    validate_mesh(mesh)
    binaries = {}
    binaries['libmpiP.so'] = digest(Path('/opt/mpiP/3.6.0/lib/libmpiP.so'))
    for app in ('simpleFoam', 'snappyHexMesh', 'potentialFoam', 'checkMesh'):
        path = FOAM/'platforms/linux64GccDPInt32Opt/bin'/app
        binaries[app] = digest(path)
    (RUN/'binary-sha256.json').write_text(json.dumps(binaries, indent=2))
    save('mesh_ready')
    for label in ('baseline', 'profile-1', 'profile-2', 'profile-3'):
        if shutil.disk_usage(RUN).free < 8*1024**3:
            raise RuntimeError('Less than 8 GiB free before next run; retain evidence and review storage')
        case = RUN/label
        evidence = RUN/'evidence'/label
        evidence.mkdir(parents=True)
        # Independent copies prevent one run's restart fields becoming another's input.
        shutil.copytree(mesh, case, symlinks=True)
        case_hashes = {str(p.relative_to(case)): digest(p) for i in range(4)
                       for p in (case/f'processor{i}/0').rglob('*') if p.is_file()}
        (evidence/'initial-fields-sha256.json').write_text(json.dumps(case_hashes, indent=2))
        cmd = parallel('simpleFoam')
        if label.startswith('profile'):
            app_index = cmd.index('simpleFoam')
            cmd[app_index:app_index] = ['env', 'LD_PRELOAD=/opt/mpiP/3.6.0/lib/libmpiP.so',
                                       'MPIP=-k 0 -t 0 -e']
        (evidence/'command.json').write_text(json.dumps(cmd, indent=2))
        capture(['bash', '-c', 'date -Is; uptime; free -b; df -B1 /; '
                 'cat /proc/pressure/cpu /proc/pressure/memory /proc/pressure/io'], case,
                evidence/'resources-before.txt')
        save('running_'+label)
        start = time.monotonic()
        capture(['/usr/bin/time', '-v', '-o', str(evidence/'time.txt'), *cmd], case, case/'log.simpleFoam')
        elapsed = time.monotonic()-start
        log = (case/'log.simpleFoam').read_text(errors='replace')
        times = [float(x) for x in re.findall(r'^Time = (\S+)', log, flags=re.M)]
        if not times or times[-1] != 500 or len(times) != 500 or '\nEnd\n' not in log:
            raise RuntimeError(f'{label}: incomplete SIMPLE run, last={times[-1:]}, count={len(times)}')
        # OpenFOAM's normal banner says "Floating point exception trapping enabled".
        # Actual signals/nonzero exits are already checked by capture().
        if re.search(r'FOAM FATAL|\bnan\b|\binf\b', log, flags=re.I):
            raise RuntimeError(f'{label}: fatal error or non-finite numerical values')
        shutil.copy2(case/'log.simpleFoam', evidence/'log.simpleFoam')
        profiles = list(case.glob('*.mpiP'))
        data = {'label': label, 'iterations': len(times), 'last_time': times[-1],
                'external_elapsed_seconds': elapsed,
                'execution_clock': re.findall(r'ExecutionTime = (\S+) s\s+ClockTime = (\S+) s', log)[-1]}
        if label.startswith('profile'):
            if len(profiles) != 1:
                raise ValueError(f'{label}: expected one mpiP report, got {profiles}')
            shutil.copy2(profiles[0], evidence/profiles[0].name)
            data['mpi_functions'] = read_profile(profiles[0])
        state['runs'].append(data)
        (evidence/'results.json').write_text(json.dumps(data, indent=2))
        save('completed_'+label)
    save('complete')
    (BASE/'experiments.exit').write_text('0\n')

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save('failed', error=str(exc), traceback=traceback.format_exc())
        (BASE/'experiments.exit').write_text('1\n')
        traceback.print_exc()
        sys.exit(1)
