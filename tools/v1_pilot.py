"""Exploratory v1 pilots on the fresh explore pool (explore namespace) and their promotion records.

    python tools/v1_pilot.py run [--tag 1] [--workers 2]   # realism -> multifidelity -> learning -> reconstruction -> tpp
    python tools/v1_pilot.py records [--tag 1]             # one pilot record per candidate (incl. the MBO pilot)

Each study runs once per tag: an existing ``results/v1/pilot/<study>-<tag>`` is reused, never replaced, so an
interrupted queue resumes where it stopped (an interrupted study leaves no run directory and starts over). A
failed study writes ``FAILED-<study>-<tag>.json`` and blocks later runs of the tag until the marker is removed. Streams per study are the union of the registered streams of the
candidates it serves; ``pilot.records`` keeps only each candidate's own streams.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lob.v1.protocol.document import Workspace  # noqa: E402
from lob.v1.research.studies import common as CM, pilot as PL, tpp  # noqa: E402
from lob.v1.research.studies import multifidelity_hub as MF  # noqa: E402

ALL = ["bybit-linear:BTCUSDT", "bybit-linear:ETHUSDT", "bybit-linear:SOLUSDT", "bybit-spot:BTCUSDT",
       "bybit-spot:ETHUSDT"]
LINEAR = ALL[:2]
STUDIES = {"realism": ALL, "multifidelity": LINEAR, "learning": LINEAR, "reconstruction": ALL, "tpp": ALL}
OUT = Path("results/v1/pilot")


def _load(target: Path) -> dict:
    return {"run": str(target), "result": json.loads((target / "result.json").read_text())}


def run(root: Path, tag: str, workers: int) -> dict:
    failed = sorted((root / OUT).glob(f"FAILED-*-{tag}.json"))
    if failed:                       # a failure needs a look before anything reruns (the task retries hourly)
        return {"blocked": {"status": "FAILED", "markers": [p.name for p in failed]}}
    acquired = set(Workspace(root).state().acquired)
    out, carry = {}, {}
    for study, streams in STUDIES.items():
        target = root / OUT / f"{study}-{tag}"
        ds = PL.explore_datasets(root, streams, acquired=acquired)
        try:
            if (target / "result.json").exists():
                r = {**_load(target), "status": "REUSED"}
            else:
                ctx = CM.Context(root, "explore")
                if study == "realism":
                    r = PL.realism(ctx, target, datasets=ds, seed=1, workers=workers)
                elif study == "multifidelity":
                    r = MF.run(ctx, target, evaluate=ds, train=None, seed=1, workers=workers,
                               gate_by_unit=carry.get("gate_by_unit"))
                elif study == "learning":
                    r = PL.learning(ctx, target, datasets=ds, f2_central=carry.get("f2_central", {}), seed=1,
                                    workers=workers)
                elif study == "reconstruction":
                    r = PL.reconstruction(ctx, target, datasets=ds, seed=1, workers=workers)
                else:
                    r = tpp.run(ctx, target, held=ds, train=None, scope="pooled", seed=1, workers=workers,
                                hypotheses=PL.TPP)
            if study == "realism":
                carry["gate_by_unit"] = r["result"]["gate_by_unit"]
            elif study == "multifidelity":
                carry["f2_central"] = r["result"]["f2_central"]
            out[study] = {"status": r["status"], "run": r["run"], "datasets": len(ds),
                          "clusters": r["result"].get("clusters")}
        except Exception:  # noqa: BLE001 - the queue reports a failed study and stops before dependants
            out[study] = {"status": "FAILED", "error": traceback.format_exc()[-3000:]}
            (root / OUT).mkdir(parents=True, exist_ok=True)
            (root / OUT / f"FAILED-{study}-{tag}.json").write_text(json.dumps(out[study], indent=1) + "\n")
            print(json.dumps({study: out[study]}, indent=1, default=str), flush=True)
            break
        print(json.dumps({study: out[study]}, indent=1, default=str), flush=True)
    return out


def records(root: Path, tag: str) -> dict:
    runs = [_load(p) for p in sorted((root / OUT).glob(f"*-{tag}")) if (p / "result.json").exists()]
    mbo = root / OUT / "mbo-1"
    if (mbo / "result.json").exists() and mbo not in [Path(r["run"]) for r in runs]:
        runs.append(_load(mbo))
    recs = PL.records(root, runs)
    (root / OUT / f"records-{tag}.json").write_text(json.dumps(recs, indent=2, sort_keys=True, default=str) + "\n")
    return recs


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("run", "records"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--tag", default="1")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    if a.command == "run":
        from lob.v1.runtime import keep_awake
        keep_awake()                              # a 14-hour queue must not stop on idle sleep
        res = run(a.root, a.tag, a.workers)
        return 0 if all(v["status"] != "FAILED" for v in res.values()) else 1
    recs = records(a.root, a.tag)
    print(json.dumps({h: {k: r.get(k) for k in ("clusters", "promote", "planning_effect")} for h, r in recs.items()},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
