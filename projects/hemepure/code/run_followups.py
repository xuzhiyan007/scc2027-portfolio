#!/usr/bin/env python3
"""Controlled 4-rank monitoring and explicit-intrinsics comparisons."""
import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from run_task1_scaling import parse_report, sha256, capture


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = Path('/opt/HemePure')
    builds = {'A': base/'build/baseline', 'B': base/'build/no-intrinsics', 'C': base/'build/sse3-only'}
    inputs = {'on': 'input-monitoring-on.xml', 'off': 'input-monitoring-off.xml'}
    original = (base/'cases/UnevenArms/input.xml').read_bytes()
    (root/inputs['on']).write_bytes(original)
    off, count = re.subn(rb'<monitoring>.*?</monitoring>', b'', original, count=1, flags=re.S)
    assert count == 1
    (root/inputs['off']).write_bytes(off)
    on_tree = ET.fromstring(original)
    on_tree.remove(on_tree.find('monitoring'))
    # Structural comparison ignoring whitespace only; monitoring is the sole change.
    def normalized(node):
        return (node.tag, sorted(node.attrib.items()), (node.text or '').strip(), [normalized(n) for n in node])
    assert normalized(on_tree) == normalized(ET.fromstring(off))
    assert ET.fromstring(original).find('monitoring/incompressibility') is not None
    assert ET.fromstring(off).find('monitoring') is None
    assert int(on_tree.find('simulation/steps').get('value')) == 10000
    shutil.copy2(base/'cases/UnevenArms/UnevenArms.gmy', root/'UnevenArms.gmy')
    shutil.copy2(__file__, root/'run_followups.py')
    shutil.copy2(Path(__file__).with_name('run_task1_scaling.py'), root/'run_task1_scaling.py')
    shutil.copy2(base/'SOURCE_VERSION.txt', root/'SOURCE_VERSION.txt')
    build_info = {}
    expected = {'A': ('ON','ON'), 'B': ('OFF','OFF'), 'C': ('ON','OFF')}
    caches = {}
    for name, directory in builds.items():
        cache_text = (directory/'CMakeCache.txt').read_text()
        cache = dict(re.findall(r'^([^/#][^:\n]*):[^=\n]+=(.*)$', cache_text, re.M))
        caches[name] = cache
        assert (cache['HEMELB_USE_SSE3'], cache['HEMELB_USE_AVX2']) == expected[name]
        assert cache['HEMELB_USE_AVX512'] == 'OFF'
        assert cache['CMAKE_BUILD_TYPE'] == 'Release'
        assert cache['HEMELB_READING_GROUP_SIZE'] == '1'
        shutil.copy2(directory/'CMakeCache.txt', root/f'CMakeCache-{name}.txt')
        flags = directory/'CMakeFiles/hemepure.dir/flags.make'
        shutil.copy2(flags, root/f'compiler-flags-{name}.txt')
        disassembly = capture(['objdump', '-d', str(directory/'hemepure')])
        instruction_lines = [line for line in disassembly.splitlines() if '\t' in line]
        vector_evidence = {'ymm_operand_lines': sum(bool(re.search(r'%ymm\d+', line)) for line in instruction_lines),
                           'xmm_operand_lines': sum(bool(re.search(r'%xmm\d+', line)) for line in instruction_lines)}
        (root/f'vector-instructions-{name}.txt').write_text('\n'.join(line for line in instruction_lines if re.search(r'%ymm\d+',line))[:24000])
        build_info[name] = {'binary': str(directory/'hemepure'), 'sha256': sha256(directory/'hemepure'),
                            'sse3': expected[name][0], 'avx2': expected[name][1], 'flags': flags.read_text(),
                            'static_vector_evidence': vector_evidence}
    common_keys = [key for key in caches['A'] if key.startswith('HEMELB_') and key not in ('HEMELB_USE_SSE3','HEMELB_USE_AVX2')]
    for name in ('B','C'):
        differences = {key:(caches['A'][key], caches[name].get(key)) for key in common_keys if caches[name].get(key) != caches['A'][key]}
        assert not differences, (name,differences)
    schedule = [(rep, group) for rep, order in enumerate(
        (('A_on','A_off','B_on','C_on'),('B_on','C_on','A_off','A_on'),('C_on','B_on','A_on','A_off')),1) for group in order]
    metadata = {'started_at':dt.datetime.now().astimezone().isoformat(),'experiment_root':str(root),
                'groups': ['A_on','A_off','B_on','C_on'], 'schedule':schedule, 'ranks':4,'steps':10000,
                'builds':build_info,'input_sha256':{k:sha256(root/v) for k,v in inputs.items()},
                'geometry_sha256':sha256(root/'UnevenArms.gmy'),
                'cpu':capture(['lscpu']),'topology':capture(['lscpu','-e=CPU,CORE,SOCKET,NODE']),
                'os':capture(['cat','/etc/os-release']),'memory':capture(['free','-b']),
                'background_processes':capture(['ps','-eo','pid,comm,pcpu','--sort=-pcpu']),
                'monitoring_definition':'Toggle only the XML monitoring block (incompressibility check); steady convergence remains disabled; independent built-in stability tester remains present.',
                'simd_definition':'Compare specified intrinsic switches, NOT globally disable compiler auto-vectorization. SSE3 #ifdef takes priority over AVX2 #elif in Lattice.h.',
                'design':'4 rank groups, 3 repeats each, 200-step excluded warmups; A_on shared by task3 and task4; no measured runs overlap compilation or backup transfers.',
                'time_definition':'report.txt Simulation total Max; MLUPS derived from sites*steps/time/1e6'}
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2))
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows = []
    def run(group,label,warmup=False):
        variant, monitoring = group.split('_')
        infile = inputs[monitoring]
        if warmup:
            infile = f'warmup-{monitoring}.xml'
            tree = ET.parse(root/inputs[monitoring]); tree.find('simulation/steps').set('value','200')
            tree.write(root/infile,encoding='utf-8',xml_declaration=True)
        binary = builds[variant]/'hemepure'
        assert sha256(binary) == build_info[variant]['sha256']
        args = ['mpirun','--allow-run-as-root','--bind-to','core','--map-by','core','--report-bindings','-np','4',str(binary),'-in',infile,'-out',label]
        print(f'START {label} {dt.datetime.now().astimezone().isoformat()}',flush=True)
        start = time.perf_counter()
        with (root/f'{label}.stdout.log').open('w') as out, (root/f'{label}.stderr.log').open('w') as err:
            result = subprocess.run(args,cwd=root,env=environment,stdout=out,stderr=err,timeout=600)
        assert result.returncode == 0, (label,result.returncode)
        record = parse_report(root/label/'report.txt',200 if warmup else 10000)
        record.update(group=group,variant=variant,monitoring=monitoring,label=label,ranks=4,
                      launcher_wall_s=time.perf_counter()-start,command=args,report=str(root/label/'report.txt'))
        print(f"DONE {label} simulation={record['simulation_s']}s MLUPS={record['mlups']:.6f}",flush=True)
        return record
    for group in ('A_on','A_off','B_on','C_on'):
        run(group,'warmup-'+group,True)
    for repeat,group in schedule:
        row=run(group,f'{group}-repeat{repeat}');row['repeat']=repeat;rows.append(row)
        (root/'metrics.json').write_text(json.dumps(rows,indent=2))
        with (root/'measurements.csv').open('w',newline='') as output:
            fields=('group','variant','monitoring','repeat','ranks','sites','steps','simulation_s','total_s','launcher_wall_s','mlups','report')
            writer=csv.DictWriter(output,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        assert all(sha256(root/file)==metadata['input_sha256'][key] for key,file in inputs.items())
    metadata['completed_at']=dt.datetime.now().astimezone().isoformat()
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (root/'COMPLETE').write_text('12 complete 10000-step runs; no instability or density violation reported. Monitoring-off runs do not perform the incompressibility check.\n')
    print('EXPERIMENT_COMPLETE',flush=True)


if __name__=='__main__':
    main()
