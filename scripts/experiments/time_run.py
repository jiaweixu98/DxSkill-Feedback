"""Observe a live Linux baseline process without modifying the frozen experiment."""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    proc = Path(f"/proc/{args.pid}")
    command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
    if "clinical_skill_loop.experiments.baseline" not in command or str(args.run) not in command:
        raise ValueError("PID does not identify this baseline run")
    ticks = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])
    boot = int(next(line.split()[1] for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime ")))
    frequency = os.sysconf("SC_CLK_TCK")
    started = boot + ticks / frequency
    timing = {
        "pid": args.pid, "command": command,
        "started_at_utc": iso(started), "started_at_unix": started,
        "start_source": "Linux /proc/stat btime + /proc/PID/stat starttime / SC_CLK_TCK",
        "boot_time_unix": boot, "process_start_ticks": ticks, "clock_ticks_per_second": frequency,
        "start_precision_note": "Boot epoch is recorded to whole seconds; allow about one second uncertainty.",
        "recorded_at_utc": iso(time.time()),
        "scope": "Baseline process launch through summary.json write; includes data validation, all cases, and scoring. Excludes model setup and later artifact audit.",
        "status": "running",
    }
    # The observer may start before the baseline creates its output directory.
    # Only the directory is created here; the baseline remains its sole writer.
    args.run.mkdir(parents=True, exist_ok=True)
    target = args.run / "timing.json"
    if target.exists():
        raise FileExistsError(target)

    def save():
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(timing, indent=2) + "\n")
        temporary.replace(target)

    save()
    print(json.dumps(timing), flush=True)
    summary = args.run / "summary.json"
    while not summary.exists():
        if not proc.exists():
            timing.update(status="process_exited_without_summary", observed_at_utc=iso(time.time()))
            save()
            raise RuntimeError("Baseline exited before writing its summary")
        time.sleep(1)
    # The writer creates the file before finishing its write; wait for valid JSON.
    while True:
        try:
            payload = summary.read_bytes()
            json.loads(payload)
            break
        except json.JSONDecodeError:
            time.sleep(0.1)
    ended = summary.stat().st_mtime
    timing.update(status="completed", finished_at_utc=iso(ended), finished_at_unix=ended,
                  finish_source="summary.json filesystem modification time",
                  wall_seconds=round(ended - started, 3),
                  summary_sha256=hashlib.sha256(payload).hexdigest())
    save()
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
