#!/usr/bin/env python3
"""Run the unchanged UnevenArms case with 1/2/4 MPI ranks on the ECS server."""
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
    simulation_s = timers["Simulation total"]["max"]
    site_count = int(sites.group(1))
    rank_sites = {int(a): int(b) for a, b in re.findall(
        r"rank:\s*(\d+), fluid sites:\s*(\d+)", text)}
    if sum(rank_sites.values()) != site_count:
        raise RuntimeError("Decomposed site count differs from total")
    return {
        "sites": site_count, "steps": actual,
        "simulation_s": simulation_s,
        "total_s": timers["Total"]["max"],
        "mlups": site_count * actual / simulation_s / 1e6,
        "rank_sites": rank_sites, "timers": timers,
    }


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metrics.json").exists():
        raise RuntimeError("Existing experiment; choose a new destination")
    source = Path("/opt/HemePure")
    case = source / "cases/UnevenArms"
    binary = source / "build/baseline/hemepure"
    for name in ("input.xml", "UnevenArms.gmy"):
        shutil.copy2(case / name, root / name)
    shutil.copy2(__file__, root / "run_task1_scaling.py")
    shutil.copy2(source / "build/baseline/CMakeCache.txt", root / "CMakeCache.txt")
    shutil.copy2(source / "SOURCE_VERSION.txt", root / "SOURCE_VERSION.txt")
    steps = int(ET.parse(root / "input.xml").find("./simulation/steps").get("value"))
    if steps != 10000:
        raise RuntimeError(f"Expected the original 10000 steps, found {steps}")
    schedule = [(r, n) for r, order in enumerate(
        ((1, 2, 4), (2, 4, 1), (4, 1, 2)), start=1) for n in order]
    metadata = {
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "experiment_root": str(root), "steps": steps,
        "binary": str(binary), "binary_sha256": sha256(binary),
        "input_sha256": sha256(root / "input.xml"),
        "geometry_sha256": sha256(root / "UnevenArms.gmy"),
        "time_definition": "report.txt Simulation total, Max column, seconds",
        "mlups_definition": "sites * completed_steps / Simulation_total_Max / 1e6; derived, not a native report field",
        "design": "3 repetitions per rank count; balanced order; sequential runs; one excluded 200-step warmup per rank count",
        "schedule": schedule,
        "os": capture(["cat", "/etc/os-release"]),
        "cpu": capture(["lscpu"]),
        "topology": capture(["lscpu", "-e=CPU,CORE,SOCKET,NODE"]),
        "memory": capture(["free", "-b"]),
        "compiler": capture(["g++", "--version"]),
        "mpi": capture(["mpirun", "--version"]),
        "cmake": capture(["cmake", "--version"]),
        "background_processes": capture(["ps", "-eo", "pid,comm,pcpu", "--sort=-pcpu"]),
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    records = []

    def run(n, label, input_file, output_dir, expected):
        args = ["mpirun", "--allow-run-as-root", "--bind-to", "core", "--map-by", "core",
                "--report-bindings", "-np", str(n), str(binary),
                "-in", input_file, "-out", output_dir]
        start = time.perf_counter()
        print(f"START {label} {dt.datetime.now().astimezone().isoformat()}", flush=True)
        with (root / f"{label}.stdout.log").open("w") as out, (root / f"{label}.stderr.log").open("w") as err:
            result = subprocess.run(args, cwd=root, env=environment, stdout=out, stderr=err, timeout=600)
        wall = time.perf_counter() - start
        if result.returncode:
            raise RuntimeError(f"{label}: mpirun returned {result.returncode}; inspect logs")
        record = parse_report(root / output_dir / "report.txt", expected)
        record.update(ranks=n, label=label, launcher_wall_s=wall, command=args,
                      report=str(root / output_dir / "report.txt"))
        print(f"DONE {label} simulation={record['simulation_s']}s MLUPS={record['mlups']:.6f}", flush=True)
        return record

    warm = ET.parse(root / "input.xml")
    warm.find("./simulation/steps").set("value", "200")
    warm.write(root / "warmup.xml", encoding="utf-8", xml_declaration=True)
    for n in (1, 2, 4):
        run(n, f"warmup-np{n}", "warmup.xml", f"warmup-np{n}", 200)
    for repeat, n in schedule:
        label = f"np{n}-repeat{repeat}"
        record = run(n, label, "input.xml", label, steps)
        record["repeat"] = repeat
        records.append(record)
        (root / "metrics.json").write_text(json.dumps(records, indent=2))
        with (root / "measurements.csv").open("w", newline="") as output:
            fields = ("ranks", "repeat", "sites", "steps", "simulation_s", "total_s", "launcher_wall_s", "mlups", "report")
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        if sha256(binary) != metadata["binary_sha256"] or sha256(root / "input.xml") != metadata["input_sha256"]:
            raise RuntimeError("Executable or measured input changed during experiment")
    metadata["completed_at"] = dt.datetime.now().astimezone().isoformat()
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (root / "COMPLETE").write_text("All 9 full simulations completed with no reported instability or density violation.\n")
    print("EXPERIMENT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
