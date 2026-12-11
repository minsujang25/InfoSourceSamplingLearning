"""Native runner integration, comparison against frozen payloads and trace parity."""
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from paper_b.experiments import run_v6_pilot
from paper_b.experiments import run_v6_scientific as scientific
from paper_b.experiments import run_v62_mechanism_closure as legacy_runner
from paper_b.experiments import v62_policies
from paper_b.experiments.v62_observer import Observer as LegacyObserver
from paper_b.extension_v8.design import configuration, policy_scope, slot_map
from paper_b.extension_v8.observers import Observer, install


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_payload(path):
    with gzip.open(path, "rt") as file:
        return json.load(file)


def canonical(value):
    return run_v6_pilot.parity_payload(value)


def difference(a, b, path="root"):
    """Comparisons ignore container ordering and accept the same NaN position."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: differing keys {sorted(a.keys() ^ b.keys())[:8]}"
        return next((d for k in a if (d := difference(a[k], b[k], f"{path}.{k}"))), None)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: unequal lengths {len(a)} != {len(b)}"
        return next((d for i, (x, y) in enumerate(zip(a, b))
                     if (d := difference(x, y, f"{path}[{i}]"))), None)
    if type(a) is not type(b) and (isinstance(a, bool) or isinstance(b, bool)):
        return f"{path}: {a!r} != {b!r}"
    if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        return None
    return f"{path}: {a!r} != {b!r}"


class Trace:
    """Streaming exact comparison of native per-source and RNG behavior."""

    def __init__(self):
        self.hash = hashlib.sha256()
        self.periods = []

    def add(self, row):
        self.hash.update(canonical(row).encode("utf-8"))
        self.hash.update(b"\n")

    def pending(self, c):
        self.add((
            int(c.model.period), int(c.pos), int(c.theta_or_delta), float(c.mu_theta), float(c.sd_theta),
            [int(s.pos) for s in c._sample_order], [int(s.pos) for s in c.credibility_ranked_sources],
            [int(s.pos) for s in c._behavioral_ranking()],
            c.num_request, c.sampled_msgs,
            [(int(s.pos), q) for s, q in c._pending_evidence_precision.items()],
            float(c._pending_mu_theta), float(c._pending_sd_theta),
            [(int(s.pos), d) for s, d in (c._pending_mu_delta or {}).items()],
            [(int(s.pos), d) for s, d in (c._pending_sd_delta or {}).items()],
            [int(s.pos) for s in (c._pending_ranking or ())],
            [(int(s.pos), p) for s, p in c.substantive_reliance_probabilities.items()],
        ))

    def committed(self, network):
        self.add((int(network.period), network.rng.bit_generator.state, network.random.getstate(),
                  [(int(c.pos), float(c.mu_theta), float(c.sd_theta), c.optimal_arm_id_history[-1],
                    [(int(s.pos), d) for s, d in c.mu_delta.items()]) for c in network.citizens]))
        self.periods.append(self.hash.hexdigest())


def run(seed, cell, horizon, *, sink=None, observe=True, trace=None, archived_observer=False):
    config, env, regime, gateways = configuration(seed, cell, horizon)
    slots = slot_map(seed, cell.suite, cell.level, config, gateways, h=cell.h)
    history = io.StringIO(newline="") if archived_observer and cell.suite == "H" and cell.archive_variant == "baseline" else None
    writer = csv.writer(history) if history is not None else None
    if writer is not None:
        writer.writerow(legacy_runner.HISTORY_HEADER)
    legacy = (LegacyObserver(cell.archive_variant, gateways, writer) if archived_observer else None)
    with policy_scope(cell, (config, env, regime, gateways), seed, slots) as order:
        observer = Observer(cell, gateways, slots, sink or (lambda *_: None), order) if observe else None
        with install(observer, trace, legacy):
            output = scientific.run_instrumented(
                seed, cell.suite, v62_policies.native_cell(cell.suite, cell.level, cell.native_mode),
                horizon, "7e2e4f6724e3" if cell.archive_variant else "extension-v8",
            )
        result = observer.finish(output, horizon) if observer is not None else {}
        extra = legacy.finish(output, horizon) if legacy is not None else {}
        if history is not None:
            extra["history_content_sha256"] = hashlib.sha256(history.getvalue().encode()).hexdigest()
    return output, result, extra, slots


@lru_cache(maxsize=2)
def history_index(root):
    found = {}
    for archive in (root / "shareable" / "histories").glob("*.zip"):
        with ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith(".history.csv.gz"):
                    require(Path(name).name not in found, f"Duplicate history member: {name}")
                    found[Path(name).name] = archive, name
    return found


def archived_compare(root, seed, cell, output, legacy):
    key = cell.archive_key(seed)
    if key is None:
        raise ValueError("Cell has no archived output")
    path = root / "production" / (key + ".json.gz")
    archived_sha = path.with_name(key + ".sha256").read_text().strip()
    require(digest(path) == archived_sha, f"Archived payload digest mismatch: {key}")
    expected = read_payload(path)
    require((expected["variant"], expected["suite"], expected["level"], expected["mode"],
             expected["seed"], expected["horizon"], expected["design_id"], expected["phase"]) ==
            (cell.archive_variant, cell.suite, cell.level, cell.native_mode, seed, 400,
             "7e2e4f6724e3", "production"), f"Archived identity mismatch: {key}")
    actual = dict(run={k: output["run"][k] for k in legacy_runner.RUN_FIELDS},
                  **{k: v for k, v in legacy.items() if k != "history_content_sha256"})
    to_compare = {k: expected[k] for k in actual}
    mismatch = difference(actual, to_compare)
    require(mismatch is None, f"{key}: {mismatch}")
    history_sha = expected.get("history_sha256")
    if history_sha is not None:
        name = key + ".history.csv.gz"
        loose = root / "production" / name
        if loose.exists():
            compressed = loose.read_bytes()
        else:
            bundle, member = history_index(root)[name]
            with ZipFile(bundle) as z:
                compressed = z.read(member)
        require(hashlib.sha256(compressed).hexdigest() == history_sha, "Archived history digest differs")
        require(hashlib.sha256(gzip.decompress(compressed)).hexdigest() == legacy["history_content_sha256"],
                f"Archived H history content differs: {key}")
        actual["history"] = "exact"
    return dict(key=key, sha256=archived_sha, compared_fields=sorted(actual),
                historical_history_sha256=history_sha)
