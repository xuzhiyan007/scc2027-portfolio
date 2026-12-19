"""Summarize downloaded run evidence without replacing the original mpiP reports."""
from pathlib import Path
import argparse
import csv
import json
import re
import statistics

p = argparse.ArgumentParser()
p.add_argument('evidence', type=Path)
p.add_argument('--output', type=Path, default=Path('output/results'))
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
runs = [json.loads(path.read_text()) for path in sorted(a.evidence.glob('*/results.json'))]
profiles = [r for r in runs if r['label'].startswith('profile-')]
if len(profiles) != 3:
    raise SystemExit(f'Expected 3 completed profiles; found {len(profiles)}')
hashes = [json.loads(path.read_text()) for path in sorted(a.evidence.glob('*/initial-fields-sha256.json'))]
if len(hashes) != 4 or any(h != hashes[0] for h in hashes):
    raise SystemExit('Initial field hashes differ or evidence is incomplete')
for run in runs:
    log = (a.evidence/run['label']/'log.simpleFoam').read_text(errors='replace')
    last = log.split('Time = 500\n')[-1]
    residuals = re.findall(r'Solving for (\w+), Initial residual = (\S+), Final residual = (\S+), No Iterations (\d+)', last)
    run['final_iteration_residuals'] = {
        field: {'initial': float(initial), 'final': float(final), 'linear_iterations': int(n)}
        for field, initial, final, n in residuals}
    if not {'Ux', 'Uy', 'Uz', 'p', 'k', 'omega'} <= set(run['final_iteration_residuals']):
        raise SystemExit(f"Incomplete final residual evidence: {run['label']}")
    run['bounding_messages'] = len(re.findall(r'^bounding ', log, re.M))
    run['final_bounding_messages'] = re.findall(r'^bounding .*$', last, re.M)
rows = []
for run in profiles:
    for row in run['mpi_functions']:
        rows.append({'run': run['label'], **row})
with (a.output/'mpi-functions-all-runs.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
names = sorted({row['function'] for row in rows})
summary = []
for name in names:
    sample = [r for r in rows if r['function'] == name]
    if len(sample) != 3:
        raise SystemExit(f'Missing profile data for {name}')
    summary.append({'function': name,
                    'median_mpi_time_seconds': statistics.median(r['mpi_time_seconds'] for r in sample),
                    'minimum_mpi_time_seconds': min(r['mpi_time_seconds'] for r in sample),
                    'maximum_mpi_time_seconds': max(r['mpi_time_seconds'] for r in sample),
                    'median_call_count': statistics.median(r['count'] for r in sample),
                    'minimum_call_count': min(r['count'] for r in sample),
                    'maximum_call_count': max(r['count'] for r in sample)})
summary.sort(key=lambda r: r['median_mpi_time_seconds'], reverse=True)
with (a.output/'mpi-functions-summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
result = {'initial_fields_identical': True, 'runs': runs, 'summary': summary,
          'top3_by_time': summary[:3],
          'top3_by_count': sorted(summary, key=lambda r: r['median_call_count'], reverse=True)[:3]}
(a.output/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
lines = ['# OpenFOAM motorBike MPI 实验结果', '',
         '4 个 MPI 进程，三个正式重复；以下排名按各函数三次观测的中位数统计。', '',
         '初始场 SHA256 一致，每次完整执行 500 次 SIMPLE 迭代。', '',
         'MPI 时间为所有 rank 的函数内累计经过时间，包含等待，不等于网络传输时间。', '']
lines += ['## 运行与数值检查', '',
          '| 运行 | SIMPLE 迭代数 | 求解器 ClockTime / s | 最后一步 p 初始残差 | 最后一步 Ux 初始残差 |',
          '|---|---:|---:|---:|---:|']
for run in runs:
    r = run['final_iteration_residuals']
    lines.append(f"| {run['label']} | {run['iterations']} | {run['execution_clock'][1]} | {r['p']['initial']:.6g} | {r['Ux']['initial']:.6g} |")
lines += ['', '采用教程固定 500 步设置；正常完成不等于已证明物理解收敛。',
          '各轮 bounding 消息数：'+', '.join(f"{r['label']}={r['bounding_messages']}" for r in runs)+'。',
          '最后一步仍存在 omega 限制处理，详见原始求解日志与 summary.json 中 final_bounding_messages。', '',
          '网格有 13 个边界高偏斜面（最大 7.65097）；通用检查保留警告，教程自带的九项质量标准均通过。', '']
for key, heading, metric in [('top3_by_time', '累计 MPI 时间前三', 'median_mpi_time_seconds'),
                             ('top3_by_count', 'MPI 调用次数前三', 'median_call_count')]:
    lines += ['## '+heading, '', '| MPI 函数 | 中位累计时间 / s | 中位调用次数 |', '|---|---:|---:|']
    for row in result[key]:
        lines.append(f"| {row['function']} | {row['median_mpi_time_seconds']:.6f} | {row['median_call_count']:,.0f} |")
    lines.append('')
(a.output/'results.md').write_text('\n'.join(lines), encoding='utf-8')
print(json.dumps({k: result[k] for k in ('initial_fields_identical', 'top3_by_time', 'top3_by_count')}, indent=2))
