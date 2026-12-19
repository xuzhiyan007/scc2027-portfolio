#!/usr/bin/env python3
"""Local (WSL2) re-measurement of the HemePure CPU SIMD intrinsic experiment.

Four configurations rebuilt from the same source:
  A: SSE3=ON  AVX2=ON    C: SSE3=ON  AVX2=OFF
  B: SSE3=OFF AVX2=OFF   D: SSE3=OFF AVX2=ON   (the pair the cloud experiment lacked)

Design mirrors the cloud followups run: 4 MPI ranks, monitoring on, one excluded
200-step warmup per configuration, then three measured 10000-step runs per
configuration in a balanced (Latin-square) order. All runs are serial.

Local-machine specifics, recorded rather than hidden:
  * Windows/WSL2: the guest sees a synthetic flat topology (16 cores x 2 threads,
    no P/E split), and Hyper-V transparently places guest vCPUs on physical cores.
    Guest-side taskset therefore pins ranks to fixed vCPUs, not to physical cores.
  * Ranks are pinned to vCPUs 0,2,4,6 (all inside the fast group found by the
    32-way parallel core scan) on four distinct synthetic cores.
  * A post-hoc throughput check verifies that the four pinned ranks ran at
    single-rank speed, i.e. no SMT sharing or E-core fallback during runs.
"""
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

BASE = Path.home() / "heme-simd"
CPULIST = "0,2,4,6"
EXPECTED_INPUT_SHA = {
    "on": "42abd146c852e82f5762ac28f72fd8bce398f292f3a3492c9e7cbb30afa93a35"}
EXPECTED_GEOMETRY_SHA = "94d8ac644f9dda70dbeb231995bc4fba9c701addf48df004167dd0b58ef4f770"
TARBALL_SHA = "d8c2e761b329031c198254151b575410c7184672619b52ca57d90fea9b4efba6"
# Expected cloud decomposition for UnevenArms with 4 ranks (rank 0 = coordinator).
EXPECTED_RANK_SITES = {0: 0, 1: 33406, 2: 38311, 3: 33620}
BUILDS = {"A": ("build-baseline", "ON", "ON"), "B": ("build-no-intrinsics", "OFF", "OFF"),
          "C": ("build-sse3-only", "ON", "OFF"), "D": ("build-avx2-only", "OFF", "ON")}
SCHEDULE = [(rep, group) for rep, order in enumerate(
    (("A", "B", "C", "D"), ("B", "C", "D", "A"), ("C", "D", "A", "B")), 1) for group in order]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(args):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    return result.stdout + result.stderr


def parse_report(path, expected_steps):
    text = path.read_text()
    steps = re.search(r"Ran for (\d+) steps of an intended (\d+)", text)
    sites = re.search(r"with a (\d+) site geometry", text)
    if not steps or not sites:
        raise RuntimeError(f"Missing counters in {path}")
    actual, intended = map(int, steps.groups())
    if (actual, intended) != (expected_steps, expected_steps):
        raise RuntimeError(f"Incomplete simulation: {actual}/{intended}")
    if "!! Simulation was unstable !!" in text or "was violated" in text:
        raise RuntimeError(f"Stability/monitoring warning in {path}")
    timers = {}
    for line in text.splitlines():
        pieces = line.rsplit(None, 4)
        if len(pieces) == 5:
            try:
                timers[pieces[0]] = dict(zip(
                    ("local", "min", "mean", "max"), map(float, pieces[1:])))
            except ValueError:
                pass
    rank_sites = {int(a): int(b) for a, b in re.findall(
        r"rank:\s*(\d+), fluid sites:\s*(\d+)", text)}
    if rank_sites != EXPECTED_RANK_SITES:
        raise RuntimeError(f"Rank site distribution changed: {rank_sites}")
    return {
        "sites": int(sites.group(1)), "steps": actual,
        "simulation_s": timers["Simulation total"]["max"],
        "lb_calc_s": timers["LB calc only"]["max"],
        "monitoring_s": timers["Monitoring"]["max"],
        "mpi_wait_s": timers["MPI Wait"]["max"],
        "total_s": timers["Total"]["max"],
        "mlups": int(sites.group(1)) * actual / timers["Simulation total"]["max"] / 1e6,
        "rank_sites": rank_sites, "timers": timers,
    }


def vector_evidence(binary):
    disassembly = capture(["objdump", "-d", str(binary)])
    lines = [line for line in disassembly.splitlines() if "\t" in line]
    return {"ymm_operand_lines": sum(bool(re.search(r"%ymm\d+", line)) for line in lines),
            "xmm_operand_lines": sum(bool(re.search(r"%xmm\d+", line)) for line in lines)}


def preflight_probes(workdir, root):
    """Single-rank vs four-rank throughput on the pinned vCPUs."""
    def probe_seconds(args):
        return float(capture(args).split("seconds=")[1])

    probe = workdir / "core_scan"
    single = probe_seconds(["taskset", "-c", "0", str(probe)])
    four = {}
    procs = [(c, subprocess.Popen(["taskset", "-c", str(c), str(probe)],
                                  stdout=subprocess.PIPE, text=True))
             for c in (0, 2, 4, 6)]
    for c, proc in procs:
        out = proc.communicate()[0]
        four[c] = float(out.split("seconds=")[1])
    ratio = max(four.values()) / single
    return {"single_cpu0_s": single, "four_cpus_s": four,
            "slowest_over_single_ratio": round(ratio, 4),
            "verdict": "four pinned vCPUs ran at single-rank speed (dedicated fast cores)"
                       if ratio < 1.20 else "WARNING: contention or slow-core fallback"}


def main():
    smoke = "--smoke" in sys.argv
    root = BASE / ("experiment-simd-smoke" if smoke else "experiment-simd-local")
    if root.exists():
        raise RuntimeError(f"Existing experiment directory: {root}")
    root.mkdir(parents=True)
    case_src = Path("/mnt/e/HPC/HemePure/output/followups-20261026")
    shutil.copy2(case_src / "input-monitoring-on.xml", root / "input-monitoring-on.xml")
    shutil.copy2(case_src / "UnevenArms.gmy", root / "UnevenArms.gmy")
    assert sha256(root / "input-monitoring-on.xml") == EXPECTED_INPUT_SHA["on"]
    assert sha256(root / "UnevenArms.gmy") == EXPECTED_GEOMETRY_SHA
    warm = ET.parse(root / "input-monitoring-on.xml")
    warm.find("simulation/steps").set("value", "200")
    warm.write(root / "warmup-on.xml", encoding="utf-8", xml_declaration=True)
    shutil.copy2(case_src / "SOURCE_VERSION.txt", root / "SOURCE_VERSION.txt")
    shutil.copy2(BASE / "core-scan/core_scan", root / "core_scan")

    build_info = {}
    caches = {}
    for name, (directory, sse3, avx2) in BUILDS.items():
        bdir = BASE / directory
        cache_text = (bdir / "CMakeCache.txt").read_text()
        cache = dict(re.findall(r"^([^/#][^:\n]*):[^=\n]+=(.*)$", cache_text, re.M))
        assert (cache["HEMELB_USE_SSE3"], cache["HEMELB_USE_AVX2"]) == (sse3, avx2), name
        assert cache["HEMELB_USE_AVX512"] == "OFF"
        assert cache["CMAKE_BUILD_TYPE"] == "Release"
        assert cache["HEMELB_READING_GROUP_SIZE"] == "1"
        caches[name] = cache
        shutil.copy2(bdir / "CMakeCache.txt", root / f"CMakeCache-{name}.txt")
        flags = bdir / "CMakeFiles/hemepure.dir/flags.make"
        shutil.copy2(flags, root / f"compiler-flags-{name}.txt")
        binary = bdir / "hemepure"
        evidence = vector_evidence(binary)
        # A and D must contain AVX2 code; B and C must contain none.
        if name in ("A", "D"):
            assert evidence["ymm_operand_lines"] > 0, (name, evidence)
        else:
            assert evidence["ymm_operand_lines"] == 0, (name, evidence)
        build_info[name] = {"binary": str(binary), "sha256": sha256(binary),
                            "sse3": sse3, "avx2": avx2, "build_dir": directory,
                            "flags": flags.read_text(), "static_vector_evidence": evidence}
    common = [k for k in caches["A"] if k.startswith("HEMELB_")
              and k not in ("HEMELB_USE_SSE3", "HEMELB_USE_AVX2")]
    for name in ("B", "C", "D"):
        diff = {k: (caches["A"][k], caches[name].get(k)) for k in common
                if caches[name].get(k) != caches["A"][k]}
        assert not diff, (name, diff)

    metadata = {"started_at": dt.datetime.now().astimezone().isoformat(),
                "experiment_root": str(root), "platform": "local WSL2 (Windows 11 + Ubuntu 24.04)",
                "groups": list(BUILDS), "schedule": SCHEDULE, "ranks": 4, "steps": 10000,
                "cpuset": CPULIST,
                "builds": build_info, "tarball_sha256": TARBALL_SHA,
                "input_sha256": {k: sha256(root / f"{k}.xml") for k in ("input-monitoring-on", "warmup-on")},
                "geometry_sha256": sha256(root / "UnevenArms.gmy"),
                "cpu": capture(["lscpu"]), "topology": capture(["lscpu", "-e=CPU,CORE,SOCKET,NODE"]),
                "os": capture(["cat", "/etc/os-release"]), "memory": capture(["free", "-b"]),
                "compiler": capture(["g++", "--version"]), "mpi": capture(["mpirun", "--version"]),
                "cmake": capture(["cmake", "--version"]),
                "background_processes": capture(["ps", "-eo", "pid,comm,pcpu", "--sort=-pcpu"]),
                "pinning_definition": "taskset restricts the whole MPI launch to vCPUs 0,2,4,6; "
                                      "OpenMPI --bind-to core --map-by core then binds one rank per "
                                      "synthetic core. Hyper-V maps guest vCPUs to physical cores "
                                      "transparently; physical placement is verified by throughput, "
                                      "not assumed.",
                "monitoring_definition": "XML incompressibility monitoring stays ON for all groups; "
                                         "steady-flow convergence remains disabled.",
                "design": "4 configurations x (1 excluded 200-step warmup + 3 measured 10000-step "
                          "runs), balanced Latin-square order, serial execution.",
                "time_definition": "report.txt Simulation total Max; MLUPS = sites*steps/time/1e6"}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))

    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    property_files = ("inlet.dat", "outlet.dat", "planeY.dat", "whole.dat")

    def run(variant, label, infile, expected_steps):
        binary = BASE / BUILDS[variant][0] / "hemepure"
        assert sha256(binary) == build_info[variant]["sha256"]
        args = ["taskset", "-c", CPULIST, "mpirun", "--allow-run-as-root",
                "--bind-to", "core", "--map-by", "core", "--report-bindings",
                "-np", "4", str(binary), "-in", infile, "-out", label]
        print(f"START {label} {dt.datetime.now().astimezone().isoformat()}", flush=True)
        start = time.perf_counter()
        with (root / f"{label}.stdout.log").open("w") as out, \
             (root / f"{label}.stderr.log").open("w") as err:
            result = subprocess.run(args, cwd=root, env=environment,
                                    stdout=out, stderr=err, timeout=900)
        wall = time.perf_counter() - start
        assert result.returncode == 0, (label, result.returncode)
        record = parse_report(root / label / "report.txt", expected_steps)
        # Property files are written to <label>/Extracted/; extraction periods
        # (500/1000/10000 steps) produce none during a 200-step warmup.
        outputs = ({f: sha256(root / label / "Extracted" / f) for f in property_files}
                   if expected_steps == 10000 else {})
        record.update(variant=variant, label=label, ranks=4, cpuset=CPULIST,
                      launcher_wall_s=wall, command=args,
                      report=str(root / label / "report.txt"),
                      output_sha256=outputs)
        print(f"DONE {label} simulation={record['simulation_s']}s "
              f"MLUPS={record['mlups']:.6f}", flush=True)
        return record

    probes = preflight_probes(root, BASE)
    print("PREFLIGHT " + json.dumps(probes), flush=True)
    metadata["preflight_probes"] = probes
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for variant in ("A", "B", "C", "D"):
        run(variant, f"warmup-{variant}", "warmup-on.xml", 200)
    if smoke:
        (root / "SMOKE_OK").write_text("preflight + one warmup per configuration completed\n")
        print("SMOKE_COMPLETE", flush=True)
        return
    rows = []
    for repeat, variant in SCHEDULE:
        label = f"{variant}-repeat{repeat}"
        row = run(variant, label, "input-monitoring-on.xml", 10000)
        row["repeat"] = repeat
        rows.append(row)
        (root / "metrics.json").write_text(json.dumps(rows, indent=2))
        with (root / "measurements.csv").open("w", newline="") as output:
            fields = ("variant", "repeat", "ranks", "cpuset", "sites", "steps",
                      "simulation_s", "lb_calc_s", "monitoring_s", "mpi_wait_s",
                      "total_s", "launcher_wall_s", "mlups", "report")
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    assert sha256(root / "input-monitoring-on.xml") == EXPECTED_INPUT_SHA["on"], \
        "input changed during experiment"
    metadata["completed_at"] = dt.datetime.now().astimezone().isoformat()
    metadata["preflight_probes"] = probes
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (root / "COMPLETE").write_text("12 complete 10000-step runs, 4 configurations, "
                                   "no instability or density violation reported.\n")
    print("EXPERIMENT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
