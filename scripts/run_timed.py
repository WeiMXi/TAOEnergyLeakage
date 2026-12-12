#!/usr/bin/env python3
"""Execute one isolated command and retain actual wall/CPU/peak-memory measurements."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import time
from pathlib import Path


def main() -> int:
    """Measure one subprocess; reserve new log and statistics files exclusively."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-path", required=True, type=Path)
    parser.add_argument("--log-path", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required after --")
    if args.stats_path.exists() or args.log_path.exists():
        parser.error("Refusing to overwrite an existing statistics file or log")
    if args.stats_path.resolve() == args.log_path.resolve():
        parser.error("Statistics and log paths must differ")
    start = time.perf_counter()
    with args.stats_path.open("x", encoding="utf-8") as statistics, args.log_path.open("x") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        elapsed = time.perf_counter() - start
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        # Linux reports KiB; macOS reports bytes. This project currently targets Linux.
        peak_bytes = usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
        record = {
            "command": command,
            "returncode": result.returncode,
            "wall_seconds": elapsed,
            "user_cpu_seconds": usage.ru_utime,
            "system_cpu_seconds": usage.ru_stime,
            "peak_resident_bytes": peak_bytes,
            "measurement": "getrusage(RUSAGE_CHILDREN); one command per fresh runner process",
        }
        statistics.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"returncode={result.returncode} wall_seconds={elapsed:.3f} peak_rss_mib={peak_bytes / 2**20:.1f}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
