"""Complete capture days of the prospective Bitstamp MBO capture and their registered pool assignment (M14, M17).

A UTC day of one pair is *complete* when finalized ``COMPLETE`` segments cover at least ``min_coverage`` of its
seconds. Every COMPLETE segment holds at least two censuses (one when every channel is live, one at close; a failed
census ends the segment as ``GAP``), so the registered "at least two censuses" condition follows from the manifests.
The check reads manifests only - never capture contents - so it is not an access and the days stay fresh.

A date enters the MBO pools when every registered stream is complete on it and the day has ended. Dates are taken in
calendar order from ``first_day``: the first ``explore_days`` go to ``mbo_explore``, the next ``confirm_days_max`` to
``mbo_confirm``. ``declare`` records each assignment once as ``declare_fresh``; a declared date is never reassigned,
and an incomplete date is skipped (it never becomes a later pool member).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path

DAY_NS = 86_400 * 10 ** 9


def _day_bounds(day: str) -> tuple[int, int]:
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    lo = int(start.timestamp()) * 10 ** 9
    return lo, lo + DAY_NS


def coverage(base: Path, pair: str, day: str) -> dict:
    """Share of the UTC day covered by finalized COMPLETE segments of ``pair`` (manifests only)."""
    lo, hi = _day_bounds(day)
    spans = []
    for m in sorted((Path(base) / pair).glob("*/capture-manifest.json")):
        info = json.loads(m.read_text())
        if info.get("status") != "COMPLETE":
            continue
        a, b = max(int(info["started_utc_ns"]), lo), min(int(info["ended_utc_ns"]), hi)
        if b > a:
            spans.append((a, b))
    spans.sort()
    covered, end = 0, lo
    for a, b in spans:
        a = max(a, end)
        if b > a:
            covered += b - a
            end = b
    return {"pair": pair, "day": day, "coverage": covered / DAY_NS, "complete_segments": len(spans),
            "censuses_at_least": 2 * len(spans)}


def assign(base: Path, rule: dict, *, now: datetime | None = None) -> list[dict]:
    """Registered pool of every ended day from ``rule['first_day']`` (complete days only, calendar order)."""
    now = now or datetime.now(timezone.utc)
    pairs = [s.split(":")[1] for s in rule["streams"]]
    day, out, n = date.fromisoformat(rule["first_day"]), [], 0
    while datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc) <= now:
        cov = {p: coverage(base, p, day.isoformat()) for p in pairs}
        ok = all(c["coverage"] >= rule["min_coverage"] for c in cov.values())
        pool = None
        if ok:
            n += 1
            pool = "mbo_explore" if n <= rule["explore_days"] else (
                "mbo_confirm" if n <= rule["explore_days"] + rule["confirm_days_max"] else None)
        out.append({"day": day.isoformat(), "complete": ok, "pool": pool, "coverage": cov})
        day += timedelta(days=1)
    return out


def dataset_id(pair: str, day: str) -> str:
    return f"bitstamp-exchange-{pair}-{day}"


def declare(ws, base: Path, rule: dict, *, now: datetime | None = None) -> list[str]:
    """Ledger ``declare_fresh`` for each newly assigned (pool, stream, date); returns the declared dataset ids."""
    state = ws.state()
    done = []
    for row in assign(base, rule, now=now):
        if row["pool"] is None:
            continue
        for stream in rule["streams"]:
            pair = stream.split(":")[1]
            ds = dataset_id(pair, row["day"])
            if ds in state.fresh:
                continue
            ws.append("declare_fresh", dataset=ds, reason=f"complete MBO capture day assigned to {row['pool']}",
                      payload={"role": row["pool"].removeprefix("mbo_"), "pool": row["pool"], "stream": stream,
                               "date": row["day"], "coverage": round(row["coverage"][pair]["coverage"], 6),
                               "complete_segments": row["coverage"][pair]["complete_segments"]})
            done.append(ds)
    return done


__all__ = ["coverage", "assign", "declare", "dataset_id"]
