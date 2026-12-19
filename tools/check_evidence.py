"""Recompute the public portfolio's main results using its preserved evidence."""
import csv
import importlib.util
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / 'projects'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_hpcg():
    directory = ROOT / 'hpcg/evidence'
    for filename, expected_score, expected_seconds in (
        ('baseline.txt', 6.33769, 602.552),
        ('submitted-long-run.txt', 8.13633, 2022.53),
    ):
        result = (directory / filename).read_text(encoding='utf-8')
        score = re.search(r'^Final Summary::HPCG result is VALID with a GFLOP/s rating of=([\d.]+)', result, re.M)
        elapsed = re.search(r'^Benchmark Time Summary::Total=([\d.]+)', result, re.M)
        require(score and float(score[1]) == expected_score, f'Unexpected HPCG score in {filename}')
        require(elapsed and float(elapsed[1]) == expected_seconds, f'Unexpected HPCG duration in {filename}')
    trials = json.loads((directory / 'layout-aba.json').read_text(encoding='utf-8'))
    scores = [trial['score_gflops'] for trial in trials]
    require(scores == [7.72396, 8.73177, 8.32523], 'HPCG layout scores differ')
    require(round(100 * (scores[2] / scores[0] - 1), 2) == 7.78, 'HPCG control drift differs')
    print('HPCG: 8.13633 GFLOP/s, 2022.53 s, VALID; layout observations verified')


def check_hemepure():
    directory = ROOT / 'hemepure'
    runner = load_module('hemepure_runner', directory / 'code/run_task1_scaling.py')
    with (directory / 'evidence/scaling-measurements.csv').open(encoding='utf-8-sig', newline='') as stream:
        measurements = list(csv.DictReader(stream))
    cases = {}
    for row in measurements:
        rank = int(row['ranks'])
        source = Path(row['report'])
        matches = list((directory / 'evidence/raw').glob(f'*/{source.parent.name}/report.txt'))
        require(len(matches) == 1, f'Expected one archived HemePure report for {source.parent.name}')
        data = runner.parse_report(matches[0], expected_steps=10000)
        require(data['simulation_s'] == float(row['simulation_s']), f'HemePure time mismatch: {matches[0]}')
        require(data['sites'] == 105337, f'HemePure lattice size mismatch: {matches[0]}')
        cases.setdefault(rank, []).append(data['simulation_s'])
    require(set(cases) == {1, 2, 4} and all(len(v) == 3 for v in cases.values()), 'Incomplete HemePure triplicates')
    times = {rank: median(observed) for rank, observed in cases.items()}
    require(times == {1: 82.1, 2: 75.9, 4: 26.1}, 'HemePure time medians differ')
    require(round(times[1] / times[4], 3) == 3.146, 'HemePure speedup differs')
    print('HemePure: 82.1 to 26.1 s, 3.146x; nine raw reports verified')


def check_openfoam():
    directory = ROOT / 'openfoam'
    runner = load_module('openfoam_runner', directory / 'code/run_experiments.py')
    runs = sorted((directory / 'evidence/runs').glob('profile-*'))
    require(len(runs) == 3, 'Expected three OpenFOAM profiling runs')
    values = {}
    for run in runs:
        report, = run.glob('*.mpiP')
        raw = runner.read_profile(report)
        saved = json.loads((run / 'results.json').read_text(encoding='utf-8'))
        require(raw == saved['mpi_functions'], f'MPI data mismatch in {run.name}')
        for row in raw:
            values.setdefault(row['function'], []).append(row)
    require(len(values) == 15 and all(len(v) == 3 for v in values.values()), 'MPI function coverage differs')
    times = sorted(((n, median(r['mpi_time_seconds'] for r in rows)) for n, rows in values.items()),
                   key=lambda item: item[1], reverse=True)
    counts = sorted(((n, median(r['count'] for r in rows)) for n, rows in values.items()),
                    key=lambda item: item[1], reverse=True)
    require([n for n, _ in times[:3]] == ['MPI_Waitall', 'MPI_Bcast', 'MPI_Allreduce'], 'MPI time rank differs')
    require(all(math.isclose(observed, expected) for (_, observed), expected in
                zip(times[:3], (33.780978, 3.216240, 2.711987))), 'MPI median times differ')
    require(dict(counts[:3]) == {'MPI_Isend': 1655048, 'MPI_Irecv': 1655048, 'MPI_Waitall': 662774},
            'MPI count rank differs')
    print('OpenFOAM: time/count rankings verified directly from three mpiP reports')


def check_yalm():
    directory = ROOT / 'yalm/evidence'
    summary = json.loads((directory / 'decode-v2-abba.json').read_text(encoding='utf-8'))
    control = summary['cells']['control']['2048']
    candidate = summary['cells']['candidate']['2048']
    calculate_reduction = lambda metric: round(100 * (1 - candidate[metric]['p50'] / control[metric]['p50']), 2)
    require(calculate_reduction('tpot_ms') == 7.53, 'YALM V2 TPOT reduction differs')
    require(calculate_reduction('request_ms') == 1.49, 'YALM V2 request reduction differs')
    with (directory / 'int8-merged-report.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require([int(row['input_tokens']) for row in rows] == [128, 512, 1024, 2048], 'YALM INT8 input sizes differ')
    for row in rows:
        rise = 100 * (float(row['int8_ttft_ms']) / float(row['fp16_ttft_ms']) - 1)
        require(math.isclose(rise, float(row['ttft_increase_percent']), abs_tol=.01), 'YALM INT8 TTFT values differ')
    reductions = [float(row['tpot_decrease_percent']) for row in rows]
    require((min(reductions), max(reductions)) == (30.43, 33.47), 'YALM reported INT8 TPOT range differs')
    print('YALM: Decode V2 raw summary verified; INT8 report table checked for numerical consistency')


if __name__ == '__main__':
    check_hpcg()
    check_hemepure()
    check_openfoam()
    check_yalm()
