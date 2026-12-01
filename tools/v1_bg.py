"""Windowless launcher for the v1 scheduled tasks (run it with ``pythonw.exe``).

    pythonw tools/v1_bg.py --log data/v1/pilot-1.log -- tools/v1_pilot.py run --tag 1

A task that runs only while the user is logged on gets a console window. Closing that window ends the job with
STATUS_CONTROL_C_EXIT (0xC000013A), which is how the 2026-11-30 pilot and capture runs died. ``pythonw`` has no
console, and the child ``python.exe`` starts with ``CREATE_NO_WINDOW``. Its stdout and stderr are appended to
``--log`` with start and exit stamps. The launcher waits for the child, so the task stays "running" for the job's
whole life; the task's IgnoreNew rule then prevents a second copy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    root = Path(__file__).resolve().parents[1]
    python = Path(sys.executable).with_name("python.exe")
    log = a.log if a.log.is_absolute() else root / a.log
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log, "ab", buffering=0) as f:
        f.write(f"[v1_bg {datetime.now(timezone.utc).isoformat(timespec='seconds')}] start {args}\n".encode())
        rc = subprocess.call([str(python), *args], cwd=root, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=flags)
        f.write(f"[v1_bg {datetime.now(timezone.utc).isoformat(timespec='seconds')}] exit {rc}\n".encode())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
