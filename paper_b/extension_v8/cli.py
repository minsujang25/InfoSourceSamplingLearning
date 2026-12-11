"""Fail-closed run planning, preflight, resource benchmark and block execution."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import gzip
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack

from paper_b.extension_v8.design import Cell, SEED_STREAM, cells, plan
from paper_b.extension_v8 import observers
from paper_b.extension_v8.runtime import archived_compare, canonical, difference, digest, require, run, Trace

SCHEMA = 1
BASE = "55264824e35c02284174e206d86955269d2b0bbc"
ROOT = Path(__file__).resolve().parents[2]
HEADERS = {
    "groups": observers.GROUP_FIELDS,
    "citizen": observers.CITIZEN_FIELDS,
    "source": observers.SOURCE_FIELDS,
    "audit": observers.EVENT_FIELDS,
}
REPORT_BLOCKS = {
    "replay": {"focal_replay", "epsilon_replay"},
    "controls": {"random_controls"},
    "sweeps": {"sweep_h", "sweep_m", "sweep_mu", "sweep_epsilon"},
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", prefix=f".{path.name}.", dir=path.parent, delete=False) as file:
        json.dump(value, file, sort_keys=True, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    os.replace(file.name, path)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def identity(archive):
    reference = archive / "MANIFEST.json"
    manifest = json.loads(reference.read_bytes())
    require(platform.system() == "Darwin" and platform.machine() == "arm64",
            "Expected native macOS ARM64")
    require(Path(sys.prefix).name == "paper-b", "Expected the existing paper-b environment")
    for path, checksum in manifest["source_hashes"].items():
        require(digest(ROOT / path) == checksum, f"Frozen source differs: {path}")
    packages = {p: metadata.version(p) for p in (*manifest["software"], "pandas", "matplotlib", "plotly")}
    require(all(packages[p] == v for p, v in manifest["software"].items())
            and sys.version == manifest["python"], "Frozen Study 2 software environment differs")
    packages_full = [list(p) for p in sorted({(d.metadata["Name"], d.version)
                    for d in metadata.distributions() if d.metadata["Name"]})]
    source_files = {str(p.relative_to(ROOT)): digest(p)
                    for p in sorted((ROOT / "paper_b" / "extension_v8").glob("*.py"))}
    return manifest, dict(schema=SCHEMA, baseline=BASE, commit=git("rev-parse", "HEAD"),
                          archive_manifest_sha256=digest(reference), extension_files=source_files,
                          software=packages, packages=packages_full, python=sys.version,
                          platform=platform.platform(), permutation_stream=SEED_STREAM)


class Tables:
    def __init__(self, stack, path, full):
        self.writers = {}
        self.counts = Counter()
        self.uncompressed = Counter()
        for name, header in HEADERS.items():
            if name != "groups" and not full:
                continue
            file = stack.enter_context(gzip.open(path / f"{name}.csv.gz", "wt", newline="",
                                                 encoding="utf-8", compresslevel=4))
            self.writers[name] = csv.writer(file)
            self.writers[name].writerow(header)
        self.preview = {}

    def add(self, name, row):
        require(len(row) == len(HEADERS[name]), f"Wrong {name} schema")
        self.writers[name].writerow(row)
        self.preview[name] = row
        self.counts[name] += 1
        # A conservative CSV character count including delimiters (all non-null types are ASCII).
        self.uncompressed[name] += sum(len(str(x)) for x in row if x is not None) + len(row)

    def verify(self, folder):
        for name, row in self.preview.items():
            with gzip.open(folder / (name + ".csv.gz"), "rt", newline="") as f:
                reader = csv.reader(f)
                require(tuple(next(reader)) == HEADERS[name], "Stored header differs")
                last = None
                count = 0
                for last in reader:
                    count += 1
                require(count == self.counts[name] and last is not None, "Stored row count differs")
                for a, b in zip(last, row):
                    eq = (a == "" if b is None else float(a) == b if isinstance(b, float) else a == str(b))
                    require(eq, f"Stored {name} value did not round-trip: {a!r}")


def validate_folder(folder, key, signature):
    receipt = json.loads((folder / "manifest.json").read_bytes())
    require(receipt["key"] == key and receipt["identity"] == signature, "Saved execution identity differs")
    for name, details in receipt["files"].items():
        file = folder / name
        require(file.stat().st_size == details["bytes"] and digest(file) == details["sha256"],
                f"Saved file differs: {key}/{name}")
    return receipt


def write_run(job):
    item, root, archive, signature, mode = job
    started = time.monotonic()
    key, seed, cell = item["key"], item["seed"], Cell(**item["config"])
    final = root / key
    if final.exists():
        require(mode == "resume", f"Existing output {key}; use --resume to validate and reuse")
        return validate_folder(final, key, signature)
    attempts = root / ".attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    trial = Path(tempfile.mkdtemp(prefix=key + ".", dir=attempts))
    # Lock is local to this output tree. Interrupted attempts are kept for inspection.
    lock = root / ("." + key + ".lock")
    lock.mkdir()
    try:
        require(not final.exists(), f"Concurrent completion of {key}")
        with ExitStack() as stack:
            tables = Tables(stack, trial, cell.full)
            outputs, info, old, slots = run(seed, cell, 400, sink=tables.add,
                                            archived_observer=cell.archive_variant is not None)
        tables.verify(trial)
        require(tables.counts["groups"] == 1200 and len(info["terminal"]) == 100
                and len(info["checkpoints"]) == 1100, "Core output coverage differs")
        if cell.full:
            require(tables.counts["citizen"] == 40000 and tables.counts["source"] ==
                    400 * sum(map(len, slots.values())) and tables.counts["audit"] >= 100,
                    "Detailed output coverage differs")
        compared = archived_compare(archive, seed, cell, outputs, old) if old else None
        fingerprints = {k: outputs["run"][k] for k in ("structural_fingerprint", "initial_state_fingerprint")}
        with gzip.open(trial / "states.json.gz", "wt", compresslevel=4) as file:
            json.dump(dict(info, topology_slots=slots, fingerprints=fingerprints), file, allow_nan=False)
        with gzip.open(trial / "states.json.gz", "rt") as file:
            check = json.load(file)
        require(check["terminal"] == info["terminal"] and check["checkpoints"] == info["checkpoints"],
                "Stored states did not round-trip")
        files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(trial.iterdir())}
        receipt = dict(schema=SCHEMA, key=key, run=item, identity=signature, comparison=compared,
                       diagnostics=info["validation"], rows=dict(tables.counts), files=files,
                       uncompressed_csv_estimate=sum(tables.uncompressed.values()),
                       seconds=time.monotonic() - started,
                       process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(trial / "manifest.json", receipt)
        require(not final.exists(), f"Concurrent completion of {key}")
        trial.rename(final)
        return receipt
    finally:
        lock.rmdir()


def parity_job(job):
    seed, cell, archive, horizon = job
    with_observer = Trace()
    without_observer = Trace()
    full_replay = horizon == 400 and cell.archive_variant is not None
    out, obs, old, _ = run(seed, cell, horizon, trace=with_observer, archived_observer=full_replay)
    plain, _, _, _ = run(seed, cell, horizon, trace=without_observer, observe=False)
    require(with_observer.periods == without_observer.periods,
            f"Observer trace parity failed at {seed}/{cell.id}")
    if canonical(out) != canonical(plain):
        raise ValueError(f"Observer output parity failed at {seed}/{cell.id}: {difference(out, plain)}")
    compare = archived_compare(archive, seed, cell, out, old) if full_replay else None
    return dict(seed=seed, cell=cell.id, periods=horizon, trace=with_observer.periods[-1],
                validation=obs["validation"], archive=compare, executions=2)


def pool_map(function, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, jobs, chunksize=1))


def validate(archive, root, manifest, fingerprint, workers):
    seed = manifest["seeds"][0]
    inventory = cells()
    focal_short = [x for x in inventory if x.full]
    archived = [x for x in inventory if x.archive_variant is not None]
    sweep_edges = [x for x in inventory if x.block in {"sweep_h", "sweep_m", "sweep_mu", "sweep_epsilon"}
                   and (x.h in (.60, .80) or x.prior_shift == 0 or x.jammer_mean in (2, 8) or x.epsilon == .50)]
    jobs = [(seed, x, archive, 26) for x in (*focal_short, *sweep_edges)]
    jobs += [(seed, x, archive, 400) for x in archived]
    jobs += [(manifest["seeds"][-1], x, archive, 400) for x in archived if x.suite == "G" and x.level == "high"]
    results = pool_map(parity_job_log, jobs, workers)
    status = "FAIL" if any("error" in result for result in results) else "PASS"
    report = dict(identity=fingerprint, checks=results, execution_count=sum(r["executions"] for r in results),
                  archive_matches=sum(r.get("archive") is not None for r in results), status=status)
    write_json(root / "preflight.json", report)
    require(status == "PASS", f"Preflight failed: {[r for r in results if 'error' in r]}")
    return {k: v for k, v in report.items() if k not in ("checks", "identity")}


def parity_job_log(job):
    seed, cell, _, horizon = job
    try:
        return parity_job(job)
    except (ArithmeticError, ValueError) as error:
        return dict(seed=seed, cell=cell.id, periods=horizon, executions=0, error=str(error))


def benchmark(archive, root, fingerprint, runs, worker_counts):
    import psutil

    full = [x for x in runs if x["archive_key"] and x["full_history"]]
    compact = [x for x in runs if x["archive_key"] and not x["full_history"]]
    count = max(worker_counts)
    full_h = [x for x in full if x["config"]["suite"] == "H" and x["config"]["policy"] == "adaptive"]
    full_g = [x for x in full if x["config"]["suite"] == "G" and x["config"]["policy"] == "adaptive"]
    trial_jobs = [job for triple in zip(full_h[:count], full_g[:count], compact[:count]) for job in triple]
    results = []
    for workers in worker_counts:
        out = root / f"workers-{workers}"
        require(not out.exists(), f"Benchmark attempt already exists: {out}")
        out.mkdir()
        stop = threading.Event()
        process = psutil.Process()
        peak = dict(rss=0, bytes=0)
        disk_before = shutil.disk_usage(out).free

        def sample():
            while not stop.is_set():
                rss = 0
                for p in [process, *process.children(recursive=True)]:
                    try:
                        rss += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak["rss"] = max(peak["rss"], rss)
                peak["bytes"] = max(peak["bytes"], disk_before - shutil.disk_usage(out).free)
                stop.wait(.25)

        thermal = lambda: subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip()
        before = thermal()
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        start = time.monotonic()
        try:
            receipts = pool_map(write_run, [(job, out, archive, fingerprint, "benchmark")
                                           for job in trial_jobs], workers)
        finally:
            stop.set()
            sampler.join()
        elapsed = time.monotonic() - start
        profiles = []
        for name in ("full_H", "full_G", "compact"):
            selected = [r for r in receipts if (f"full_{r['run']['config']['suite']}" if r["run"]["full_history"]
                                                 else "compact") == name]
            sizes = [sum(f["bytes"] for f in r["files"].values()) +
                     (out / r["key"] / "manifest.json").stat().st_size for r in selected]
            profiles.append(dict(name=name, n=len(selected), mean_bytes=sum(sizes)/len(sizes),
                                 max_bytes=max(sizes),
                                 mean_seconds=sum(r["seconds"] for r in selected)/len(selected),
                                 max_uncompressed_csv=max(r["uncompressed_csv_estimate"] for r in selected)))
        result = dict(workers=workers, executions=len(receipts), seconds=elapsed,
                      runs_hour=len(receipts) * 3600 / elapsed, peak_rss_bytes=peak["rss"],
                      peak_disk_delta_bytes=max(peak["bytes"], disk_before-shutil.disk_usage(out).free),
                      disk_before_bytes=disk_before, disk_after_bytes=shutil.disk_usage(out).free,
                      thermal_before=before, thermal_after=thermal(), profiles=profiles)
        results.append(result)
        write_json(root / "benchmarks.json", dict(identity=fingerprint, measurements=results))
        print(json.dumps(result), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "validate", "benchmark", "production"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--benchmark-workers", type=int, nargs="+", default=[8, 12])
    parser.add_argument("--block", choices=REPORT_BLOCKS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-production", action="store_true")
    args = parser.parse_args()
    archive, root = args.archive.resolve(), args.output.resolve()
    require(root != archive.parents[2] and not root.is_relative_to(archive.parents[1])
            and not root.is_relative_to(archive.parents[2] / "paperb_gate0e_results")
            and not root.is_relative_to(ROOT),
            "Choose a distinct output root outside the historical results and source checkout")
    require(args.workers > 0 and min(args.benchmark_workers) > 0, "Worker count must be positive")
    manifest, fingerprint = identity(archive)
    runs = plan(manifest)
    if args.mode == "plan":
        write_json(root / "run_plan.json", dict(schema=SCHEMA, identity=fingerprint, runs=runs))
        print(f"Planned {len(runs)} executions")
        return
    if args.mode == "validate":
        print(json.dumps(validate(archive, root / "validation", manifest, fingerprint, args.workers)))
        return
    if args.mode == "benchmark":
        preflight = json.loads((root / "validation" / "preflight.json").read_bytes())
        require(preflight["status"] == "PASS" and preflight["identity"] == fingerprint,
                "Pass validation for this source and environment before benchmarking")
        benchmark(archive, root / "benchmark", fingerprint, runs, args.benchmark_workers)
        return
    require(args.block is not None, "Choose replay, controls or sweeps")
    selected = [r for r in runs if r["config"]["block"] in REPORT_BLOCKS[args.block]]
    if args.dry_run:
        print(json.dumps(dict(block=args.block, executions=len(selected), workers=args.workers)))
        return
    require(args.authorize_production, "Explicit author production instruction required")
    readiness = json.loads((root / "readiness.json").read_bytes())
    require(readiness["status"] == "READY" and readiness["identity"] == fingerprint,
            "No passing readiness record for this source/environment")
    require(args.workers == readiness["workers"], "Use the validated worker count")
    require(shutil.disk_usage(root).free >= readiness["minimum_free_bytes"][args.block],
            "Available disk is below the readiness budget for this block")
    output = root / "production"
    output.mkdir(exist_ok=True)
    block_order = list(REPORT_BLOCKS)
    for previous in block_order[:block_order.index(args.block)]:
        marker = json.loads((output / (previous + ".complete.json")).read_bytes())
        require(marker["identity"] == fingerprint and marker["status"] == "PASS", "Previous block incomplete")
    mode = "resume" if args.resume else "production"
    reports = pool_map(write_run, [(r, output, archive, fingerprint, mode) for r in selected], args.workers)
    require({r["key"] for r in reports} == {r["key"] for r in selected}, "Completed key coverage mismatch")
    write_json(output / (args.block + ".complete.json"),
               dict(identity=fingerprint, status="PASS", executions=len(reports)))


if __name__ == "__main__":
    main()
