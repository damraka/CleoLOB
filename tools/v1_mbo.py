"""Bitstamp MBO capture upkeep, registered day declaration and the one-time H15 pilot (explore namespace).

    python tools/v1_mbo.py status      # manifest-only coverage and pool of every ended day (not an access)
    python tools/v1_mbo.py declare     # declare_fresh each newly complete day in its registered MBO pool
    python tools/v1_mbo.py auto        # restart a stale capture, declare, and run the H15 pilot once the
                                       # mbo_explore pool holds its registered number of days

``auto`` is what the scheduled task runs. The pilot runs only when every registered explore day is declared (the
pilot cluster count is then exactly ``explore_days``), and only once: an existing pilot result is never replaced.
Confirm days are declared as they complete but never read here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lob.v1.data import capture_days as CD  # noqa: E402
from lob.v1.protocol.document import Workspace  # noqa: E402

CAPTURE = Path("data/v1/capture")
STALE_S = 900.0
TOTAL_S = 45 * 86_400


def _rule(root: Path) -> dict:
    return Workspace(root).load()["mbo_pools"]


def _pairs(rule: dict) -> list[str]:
    return [s.split(":")[1] for s in rule["streams"]]


def status(root: Path) -> list[dict]:
    rows = CD.assign(root / CAPTURE / "bitstamp", _rule(root))
    return [{"day": r["day"], "complete": r["complete"], "pool": r["pool"],
             "coverage": {p: round(c["coverage"], 4) for p, c in r["coverage"].items()}} for r in rows]


def _last_write(pair_dir: Path) -> float:
    segs = sorted(d for d in pair_dir.glob("*") if d.is_dir()) if pair_dir.exists() else []
    if not segs:
        return 0.0
    return max([segs[-1].stat().st_mtime] + [f.stat().st_mtime for f in segs[-1].iterdir()])


def ensure_capture(root: Path, rule: dict) -> dict:
    """Start a capture for every pair whose newest segment has not been written for ``STALE_S`` seconds."""
    if (root / CAPTURE / "STOP").exists():
        return {"stopped": True}
    out = {}
    for pair in _pairs(rule):
        age = time.time() - _last_write(root / CAPTURE / "bitstamp" / pair)
        if age < STALE_S:
            out[pair] = "live"
            continue
        logs = root / CAPTURE / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        with open(logs / f"{pair}.out", "ab") as o, open(logs / f"{pair}.err", "ab") as e:
            subprocess.Popen([sys.executable, "-m", "lob.v1.data.connectors.bitstamp_capture", "--pair", pair,
                              "--total-seconds", str(TOTAL_S), "--stop-file", str(CAPTURE / "STOP")],
                             cwd=root, stdout=o, stderr=e, stdin=subprocess.DEVNULL, creationflags=flags,
                             close_fds=True)
        out[pair] = f"restarted (stale {age:.0f} s)"
    return out


def declare(root: Path) -> list[str]:
    return CD.declare(Workspace(root), root / CAPTURE / "bitstamp", _rule(root))


def explore_dates(root: Path) -> list[str]:
    state = Workspace(root).state()
    return sorted({p["date"] for p in state.fresh.values() if p.get("pool") == "mbo_explore"})


def pilot(root: Path, *, tag: str = "1") -> dict:
    from lob.v1.research.studies import common as CM, pilot as PL
    rule = _rule(root)
    dates = explore_dates(root)
    if len(dates) != rule["explore_days"]:
        return {"pilot": "WAITING", "explore_dates": dates, "registered": rule["explore_days"]}
    target = root / f"results/v1/pilot/mbo-{tag}"
    if target.exists():
        return {"pilot": "DONE", "run": str(target)}
    r = PL.mbo(CM.Context(root, "explore"), target, seed=1)
    return {"pilot": r["status"], "run": r["run"], "clusters": r["result"]["clusters"].get("H15")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("status", "declare", "auto"))
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args(argv)
    root = a.root.resolve()
    os.chdir(root)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if a.command == "status":
        print(json.dumps(status(root), indent=1))
    elif a.command == "declare":
        print(json.dumps({"at": stamp, "declared": declare(root)}))
    else:
        rule = _rule(root)
        out = {"at": stamp, "capture": ensure_capture(root, rule), "declared": declare(root)}
        out.update(pilot(root))
        print(json.dumps(out, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
