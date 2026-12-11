"""Show progress for the existing Paper B production CLI from published receipts."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


BLOCKS = {
    "replay": {"focal_replay", "epsilon_replay"},
    "controls": {"random_controls"},
    "sweeps": {"sweep_h", "sweep_m", "sweep_mu", "sweep_epsilon"},
}


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def elapsed_text(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    """Count atomically published run receipts; the native CLI validates the block."""

    def __init__(self, output, block):
        self.root = output / "production"
        self.block = block
        plan = read_json(output / "run_plan.json")
        self.identity = plan["identity"]
        planned = {row["key"]: row["config"]["block"] for row in plan["runs"]}
        if len(planned) != len(plan["runs"]):
            raise ValueError("run_plan.json contains duplicate run keys")
        self.keys = set(planned)
        self.block_keys = {key for key in planned if planned[key] in BLOCKS[block]}
        if not self.block_keys:
            raise ValueError(f"No {block} keys in run_plan.json")
        self.completed = set()
        self.scan()
        self.initial = self.block_count
        self.started = time.monotonic()

    @property
    def block_count(self):
        return len(self.completed & self.block_keys)

    def scan(self):
        if not self.root.is_dir():
            return
        for path in self.root.iterdir():
            key = path.name
            if key not in self.keys or key in self.completed:
                continue
            try:
                receipt = read_json(path / "manifest.json")
            except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
                continue
            if receipt.get("key") == key and receipt.get("identity") == self.identity:
                self.completed.add(key)

    def emit(self, status, detail=""):
        self.scan()
        elapsed = time.monotonic() - self.started
        done = self.block_count
        total = len(self.block_keys)
        new = done - self.initial
        eta = elapsed_text((total - done) * elapsed / new) if new else "--:--:--"
        if done == total:
            eta = elapsed_text(0)
        speed = f"{new * 60 / elapsed:.1f} runs/min" if new and elapsed else "-- runs/min"
        now = datetime.now().astimezone().strftime("%H:%M:%S")
        print(
            f"[{now}] {self.block} {status} | {done:,}/{total:,} ({100 * done / total:.1f}%)"
            f" | overall {len(self.completed):,}/{len(self.keys):,}"
            f" | elapsed {elapsed_text(elapsed)} | ETA {eta} | {speed}{detail}",
            flush=True,
        )

    def block_passed(self):
        self.scan()
        try:
            marker = read_json(self.root / f"{self.block}.complete.json")
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        return (self.block_count == len(self.block_keys) == marker.get("executions")
                and marker.get("status") == "PASS"
                and marker.get("identity") == self.identity)


def run_with_progress(command, worktree, output, block, interval):
    progress = Progress(output, block)
    progress.emit("START")
    child = subprocess.Popen(command, cwd=worktree)
    try:
        while True:
            try:
                code = child.wait(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                progress.emit("RUNNING")
    except KeyboardInterrupt:
        # Terminal Ctrl-C is delivered to the same foreground group as the native CLI.
        progress.emit("INTERRUPTED")
        return 130
    if code:
        progress.emit("FAILED", f" | exit {code}")
        return code if code > 0 else 128 - code
    if not progress.block_passed():
        progress.emit("FAILED", " | expected PASS marker or run receipt missing")
        return 1
    progress.emit("PASS")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, required=True, help="Validated simulator checkout")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", choices=BLOCKS, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--interval", type=float, default=15, help="Seconds between progress lines")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-production", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.authorize_production:
        parser.error("use --dry-run or explicitly pass --authorize-production")
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be a finite positive number")
    worktree, archive, output = (p.resolve() for p in (args.worktree, args.archive, args.output))
    command = [
        sys.executable, "-B", "-m", "paper_b.extension_v8.cli", "production",
        "--archive", str(archive), "--output", str(output),
        "--block", args.block, "--workers", str(args.workers),
    ]
    for flag in ("resume", "authorize_production", "dry_run"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if args.dry_run:
        return subprocess.call(command, cwd=worktree)
    return run_with_progress(command, worktree, output, args.block, args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
