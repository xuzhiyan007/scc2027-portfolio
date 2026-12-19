"""Small, predeclared, nonnegative surrogate models; no PMU claims."""
import itertools
import json
from collections import defaultdict
from pathlib import Path
import statistics as stats
import numpy as np

MODULES = ('MG', 'SpMV', 'DDOT', 'WAXPBY')
CONFIGS = [(8, 1), (4, 1), (16, 2), (32, 1), (8, 2), (16, 1)]


def features(p, t, module, variant):
    # Nonzero floor is phenomenological, NOT an identified DRAM time.
    if module == 'MG':
        values, labels = [1., 1./p], ['floor', '1/P']
    elif module == 'DDOT':
        values, labels = [1., 1./(p*t), np.log2(p)], ['floor', '1/(P*T)', 'log2(P)']
    else:
        values, labels = [1., 1./(p*t)], ['floor', '1/(P*T)']
    if variant == 'M1':
        # Eight was the previous independent STREAM best thread count.
        values.append(float(max(p*t-8, 0)))
        labels.append('max(P*T-8,0)')
    return np.array(values), labels


def nnls_small(x, y):
    """Exact active-subset enumeration, at most four coefficients."""
    best = np.zeros(x.shape[1])
    error = float(y@y)
    for n in range(1, x.shape[1]+1):
        for active in itertools.combinations(range(x.shape[1]), n):
            coef = np.linalg.lstsq(x[:, active], y, rcond=None)[0]
            if np.any(coef < -1e-9):
                continue
            trial = np.zeros(x.shape[1])
            trial[list(active)] = np.maximum(coef, 0)
            loss = float(np.sum((x@trial-y)**2))
            if loss < error:
                best, error = trial, loss
    return best


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['phase'] != 'final':
            groups[(row['mpi'], row['omp'])].append(row)
    return [{'mpi': p, 'omp': t, 'n': len(a),
             'score': stats.median(r['score_gflops'] for r in a),
             'total_ms': stats.median(r['seconds_per_iteration']*1000 for r in a),
             'module_ms': {k: stats.median(r['milliseconds_per_iteration'][k] for r in a) for k in MODULES}}
            for (p, t), a in sorted(groups.items())]


def fit(rows, variant):
    result = {}
    for module in MODULES:
        x = np.array([features(r['mpi'], r['omp'], module, variant)[0] for r in rows])
        y = np.array([r['module_ms'][module] for r in rows])
        result[module] = dict(zip(features(1, 1, module, variant)[1], nnls_small(x, y).tolist()))
    return result


def predict(model, p, t, variant):
    output = {k: float(features(p, t, k, variant)[0]@np.array(list(model[k].values()))) for k in MODULES}
    return {'module_ms': output, 'total_ms': sum(output.values())}


def freeze(old_root, output):
    from datetime import datetime
    import hashlib
    old_path = Path(old_root)/'runs.json'
    rows = aggregate(json.loads(old_path.read_text(encoding='utf-8')))
    variants = {}
    for variant in ('M0', 'M1'):
        cv = []
        for i, row in enumerate(rows):
            prediction = predict(fit(rows[:i]+rows[i+1:], variant), row['mpi'], row['omp'], variant)
            cv.append({'mpi': row['mpi'], 'omp': row['omp'], 'observed_ms': row['total_ms'],
                       'predicted_ms': prediction['total_ms'],
                       'absolute_relative_error': abs(prediction['total_ms']/row['total_ms']-1)})
        variants[variant] = {'coefficients': fit(rows, variant), 'leave_configuration_out': cv,
                             'cv_mape': stats.mean(r['absolute_relative_error'] for r in cv)}
    # Extra contention feature requires >=10% relative CV error improvement.
    selected = 'M1' if variants['M1']['cv_mape'] < .9*variants['M0']['cv_mape'] else 'M0'
    result = {'frozen_at': datetime.now().astimezone().isoformat(),
              'training_source': str(old_path), 'training_sha256': hashlib.sha256(old_path.read_bytes()).hexdigest(),
              'training_configurations': rows, 'models': variants, 'selected': selected,
              'selection_rule': 'M1 only if its old-data leave-configuration-out MAPE improves by >=10%; otherwise M0',
              'held_out_new_configurations': [[4,1],[16,2],[32,1]],
              'notes': ['Nonnegative empirical time models, not a calibrated causal decomposition.',
                        'M1 occupancy penalty is a hypothesis, not proof of DRAM saturation.',
                        'Prediction is ms per CG iteration, not weighted HPCG score.',
                        'P32 extrapolates beyond old P<=16; predictions can fail.'],
              'predictions': [{'mpi': p, 'omp': t, **predict(variants[selected]['coefficients'],p,t,selected)}
                              for p,t in CONFIGS]}
    Path(output).write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'selected': selected, 'cv_mape': {k:v['cv_mape'] for k,v in variants.items()},
                      'predictions': result['predictions']}, ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('old_root')
    parser.add_argument('output')
    args = parser.parse_args()
    freeze(args.old_root, args.output)
