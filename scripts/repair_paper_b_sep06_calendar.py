"""Remove only the verified, identical SEP-06 v1 calendar duplicates.

Read a completed analysis, never production runs. Publish a new sibling directory
only after checking each output against the original. Optionally stage matching
anonymous review ZIPs under submission/ without editing the supplied ZIPs.
"""

import argparse
import csv
import gzip
import hashlib
import io
from itertools import islice, product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from paper_b_sep06 import (CHECKPOINTS, EFFECT, ESTIMATE, G_GROUPS, HORIZON, TARGETS,
                           digest, effect_catalog, g_effects, read, require)
from sep06.feedback import CALENDAR_METRICS

FLAG = "jammer_delivered_any"
# v1 emitted the class-specific flag twice, once after jammer_delivery_share.
FIRST = CALENDAR_METRICS.index("jammer_delivery_share") + 1
LEGACY = CALENDAR_METRICS[:FIRST] + (FLAG,) + CALENDAR_METRICS[FIRST:]
SECOND = LEGACY.index(FLAG, FIRST + 1)
CALENDAR = "g_calendar.csv.gz"
SEED = "g_calendar_seed_checkpoints.csv.gz"
MARKER = "analysis.complete.json"
AGG = "sep06-aggregate-tables.zip"
REVIEW = "sep06-review.zip"
TABLES = ("terminal_estimates.csv", "threshold_estimates.csv", "ecdf_exact_levels.csv",
          "ecdf_common_grid.csv", "g_audit.csv", "g_calendar.csv")
REVIEW_FILES = ("README.md", "cells.csv.gz", "terminal_seed.csv.gz", "g_audit_seed.csv.gz",
                "verify_estimates.py", "draw_audits.py", "draw_main_figures.py")
CSV_HEADER = (*EFFECT, "group", "target", "period", "h_before", "h_after", "metric", *ESTIMATE)
KEY = ("cell", "seed", "group", "target", "h_after")


def progress(message):
    print(message, flush=True)


def calendar_blocks(effects):
    for e in effects:
        label = e.label()
        prefix = [str(label[k]) for k in EFFECT]
        hours = CHECKPOINTS if e.name == "policy_interaction" else range(HORIZON + 1)
        for group, target, h in product(G_GROUPS, TARGETS, hours):
            t = str(h - 1) if h else ""
            yield prefix + [group, target, t, t, str(h)]


def calendar_rows(reader, effects):
    require(next(reader, None) == list(CSV_HEADER), "Unexpected calendar header")
    yield CSV_HEADER
    for i, key in enumerate(calendar_blocks(effects), 1):
        block = list(islice(reader, len(LEGACY)))
        require(len(block) == len(LEGACY), f"Truncated calendar block {i}")
        require(block[FIRST] == block[SECOND], f"Conflicting {FLAG} rows in block {i}")
        for j, (metric, row) in enumerate(zip(LEGACY, block)):
            require(len(row) == len(CSV_HEADER) and row[:len(key)] == key
                    and row[len(key)] == metric, f"Unexpected calendar key in block {i}: {metric}")
            if j != FIRST:
                yield row
    require(next(reader, None) is None, "Extra calendar rows")


def checkpoint_rows(reader, cells, seeds):
    require(next(reader, None) == [*KEY, *LEGACY], "Unexpected v1 checkpoint header")
    yield (*KEY, *CALENDAR_METRICS)
    first, second = len(KEY) + FIRST, len(KEY) + SECOND
    for cid, group, target, h, seed in product(sorted(cells), G_GROUPS, TARGETS, CHECKPOINTS, seeds):
        key = [cid, str(seed), group, target, str(h)]
        row = next(reader, None)
        require(row is not None and len(row) == len(KEY) + len(LEGACY)
                and row[:len(KEY)] == key, f"Unexpected checkpoint key: {key}")
        require(row[first] == row[second], f"Conflicting {FLAG} columns: {key}")
        del row[first]
        yield row
    require(next(reader, None) is None, "Extra checkpoint rows")


def rewrite(src, dst, transform, args, expected):
    """Do not parse numbers. Check every retained CSV field, including empty values."""
    for checking in (False, True):
        phase = "verify" if checking else "write"
        progress(f"{phase} {src.name}")
        with gzip.open(src, "rt", encoding="utf-8", newline="") as old, \
             gzip.open(dst, "rt" if checking else "xt", encoding="utf-8", newline="",
                       compresslevel=4) as new:
            rows = transform(csv.reader(old, strict=True), *args)
            if checking:
                actual = csv.reader(new, strict=True)
            else:
                output = csv.writer(new)
            for n, row in enumerate(rows):
                if checking:
                    require(next(actual, None) == list(row), f"{src.name}: read-back mismatch at {n}")
                else:
                    output.writerow(row)
                if n and (n % 250000 == 0 or n == expected):
                    progress(f"  {phase} {n:,}/{expected:,}")
            require(n == expected, f"Unexpected row count for {src.name}: {n}")
            if checking:
                require(next(actual, None) is None, f"Unexpected trailing rows in {dst.name}")


def stream_hash(f):
    return hashlib.file_digest(f, "sha256").hexdigest()


def review_payload(folder):
    """Keep the anonymous files only, with a verified link to the paired aggregate ZIP."""
    with ZipFile(folder / REVIEW) as z:
        require(sorted(z.namelist()) == sorted((*REVIEW_FILES, "SHA256SUMS")),
                "Unexpected review package members")
        data = {name: z.read(name) for name in REVIEW_FILES}
        lines = z.read("SHA256SUMS").decode().splitlines()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
    hashes["../" + AGG] = digest(folder / AGG)
    require(sorted(lines) == sorted(f"{v}  {k}" for k, v in hashes.items()),
            "Review package checksums do not match")
    return data


def stage_packages(supp, src, draft):
    folder = draft / "submission"
    folder.mkdir()
    payload = review_payload(supp)
    for name, data in payload.items():
        if name.endswith(".csv.gz"):
            with gzip.open(io.BytesIO(data)) as a, gzip.open(src / name) as b:
                require(stream_hash(a) == stream_hash(b), f"Review input mismatch: {name}")
    expected = {}
    with ZipFile(supp / AGG) as old, ZipFile(folder / AGG, "x", ZIP_DEFLATED) as new:
        require(sorted(old.namelist()) == sorted(TABLES), "Unexpected aggregate package members")
        for name in TABLES:
            progress(f"  packaging {name}")
            with old.open(name) as a, gzip.open(src / (name + ".gz")) as b:
                require(stream_hash(a) == stream_hash(b), f"Original package mismatch: {name}")
            with gzip.open(draft / (name + ".gz")) as a, new.open(name, "w") as b:
                shutil.copyfileobj(a, b, length=1024 * 1024)
            with gzip.open(draft / (name + ".gz")) as a:
                expected[name] = stream_hash(a)
    with ZipFile(folder / AGG) as z:
        for name, checksum in expected.items():
            with z.open(name) as f:
                require(stream_hash(f) == checksum, f"Packaged table mismatch: {name}")
    with ZipFile(folder / REVIEW, "x", ZIP_DEFLATED) as z:
        lines = []
        for name, data in payload.items():
            z.writestr(name, data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        lines.append(f"{digest(folder / AGG)}  ../{AGG}\n")
        z.writestr("SHA256SUMS", "".join(lines))
    require(review_payload(folder) == payload, "Review payload changed")
    return {name: digest(folder / name) for name in (AGG, REVIEW)}


def calendar_plan(src):
    cells = {}
    with gzip.open(src / "cells.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, strict=True):
            cid = row.pop("cell")
            require(cid not in cells, f"Duplicate cell: {cid}")
            for field in ("h", "prior_shift", "jammer_mean", "epsilon"):
                row[field] = float(row[field]) if row[field] else None
            cells[cid] = row
    effects = g_effects(effect_catalog(cells))
    g_cells = [cid for cid, c in cells.items() if c["suite"] == "G"]
    require(len(cells) == 58 and len(g_cells) == 10 and len(effects) == 22,
            "Unexpected SEP-06 design")
    return effects, g_cells


def record(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def repair(src, out, supplement=None):
    require(src.is_dir() and out.parent == src.parent, "Choose a sibling of the v1 analysis")
    require(not out.exists() and not out.is_symlink(), "Output already exists; choose a fresh name")
    marker = src / MARKER
    parent_hash = digest(marker)
    meta = read(marker)
    require(meta["schema"] == 1 and meta["status"] == "PASS" and "calendar_repair" not in meta
            and meta["run_count"] == 5800 and meta["bootstrap"]["draws"] == 10000,
            "Expected the completed original SEP-06 v1 analysis")
    seeds = meta["seed_ids"]
    require(len(seeds) == 100 and seeds == sorted(set(seeds)), "Expected 100 unique ordered seeds")
    files = meta["files"]
    require(len(files) == 19 and {CALENDAR, SEED, "cells.csv.gz"} <= files.keys(),
            "Incomplete v1 analysis inventory")
    progress(f"[1/4] Checking {len(files)} original files against {MARKER}")
    with tempfile.TemporaryDirectory(prefix=".calendar-", dir=out.parent) as tmp:
        draft = Path(tmp) / "result"
        draft.mkdir()
        for name, expected in files.items():
            path = src / name
            require(Path(name).name == name and name != MARKER and path.is_file()
                    and not path.is_symlink() and record(path) == expected, f"Input mismatch: {name}")
            if name not in (CALENDAR, SEED):
                shutil.copyfile(path, draft / name)
                require(record(draft / name) == expected, f"Copy mismatch: {name}")
        effects, g_cells = calendar_plan(draft)
        blocks = sum(1 for _ in calendar_blocks(effects))
        rows = blocks * len(CALENDAR_METRICS)
        checkpoints = len(g_cells) * len(G_GROUPS) * len(TARGETS) * len(CHECKPOINTS) * len(seeds)
        require(len(CALENDAR_METRICS) == len(set(CALENDAR_METRICS)) == 42,
                "Expected 42 unique calendar metrics")
        progress("[2/4] Checking checkpoint keys and duplicate columns")
        rewrite(src / SEED, draft / SEED, checkpoint_rows, (g_cells, seeds), checkpoints)
        progress("[3/4] Checking calendar keys, duplicate rows and all retained fields")
        rewrite(src / CALENDAR, draft / CALENDAR, calendar_rows, (effects,), rows)
        progress("[4/4] Validating submission archives and provenance" if supplement else
                 "[4/4] Recording provenance")
        packages = stage_packages(supplement, src, draft) if supplement else {}
        require(digest(marker) == parent_hash, "Input manifest changed during repair")
        original = {name: files[name] for name in (CALENDAR, SEED)}
        for name, before in original.items():
            require(record(src / name) == before, f"Input changed during repair: {name}")
            files[name] = record(draft / name)
        repo = Path(__file__).resolve().parents[1]
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                           text=True).strip()
        sources = [Path(__file__).resolve(), repo / "scripts" / "paper_b_sep06.py",
                   *sorted((repo / "scripts" / "sep06").glob("*.py"))]
        # The original analysis commit and bootstrap fields still describe the estimates.
        meta["calendar_repair"] = dict(
            status="PASS", parent_manifest_sha256=parent_hash, original_files=original,
            repair_commit=revision, source_sha256={str(p.relative_to(repo)): digest(p) for p in sources},
            metric=FLAG, metrics_per_key=len(CALENDAR_METRICS),
            input_calendar_rows=blocks * len(LEGACY), removed_rows=blocks, calendar_rows=rows,
            checkpoint_rows=checkpoints, checkpoint_columns=len(KEY) + len(CALENDAR_METRICS),
            removed_checkpoint_columns=1, all_retained_fields_verified=True,
            unchanged_files=len(files) - 2, simulation_runs=0, bootstrap_recomputed=False,
            submission_sha256=packages)
        (draft / MARKER).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        require(not out.exists() and not out.is_symlink(), "Output appeared during repair")
        draft.rename(out)
    progress(f"PASS | calendar {rows:,} rows ({blocks:,} duplicates removed), "
             f"checkpoints {checkpoints:,} rows x {len(KEY) + len(CALENDAR_METRICS)} columns, "
             f"{len(packages)} ZIPs | {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Original sep06_v1 analysis folder")
    ap.add_argument("--output", type=Path, required=True, help="New sibling directory")
    ap.add_argument("--supplement", type=Path, help="Folder containing both original review ZIPs")
    a = ap.parse_args()
    require(Path(sys.prefix).name == "paper-b", "Use the existing paper-b environment")
    repair(a.input.expanduser().resolve(), a.output.expanduser().absolute(),
           a.supplement.expanduser().resolve() if a.supplement else None)


if __name__ == "__main__":
    main()
