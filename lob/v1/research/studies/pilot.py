"""Exploratory pilots of the pilot-promoted candidates (M6) and their promotion records.

Every pilot reads the explore pool only (the explore namespace; nothing guarded). Split, per stream: the first half
of the stream's explore dates in calendar order train, the second half evaluates (the multifidelity convention, so
the realism gate of an evaluation unit and the F4 generators it gates share one training set). Each hub runner
returns ``{"units": {H: {dataset: value}}, "compute_hours": h}`` like the other studies, and ``records`` turns the
union of all runs into one ``pilot_record`` per candidate for ``promotion.decide_all``.

* ``realism``        H13, H16, H19, H23, H24, H25, H28 (+ the per-unit gate used by H20 / H32 / H35 / H47);
* ``multifidelity``  H20, H29-H40, H44, H47 (``multifidelity_hub.run`` with the per-unit gate);
* ``reconstruction`` H14, H17, H18, H27, H42 (H42: training half = the frozen fit, evaluation half prequential);
* ``learning``       H41, H43 (H43 on the F2 central costs of the multifidelity run);
* ``mbo``            H15 on the declared ``mbo_explore`` capture days;
* ``tpp``            H21, H22, H26 (``tpp.run``, leave-one-date-out pilot folds).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from ...protocol import document as D
from . import common as CM

REALISM = ("H13", "H16", "H19", "H23", "H24", "H25", "H28")
RECONSTRUCTION = ("H14", "H17", "H18", "H27", "H42")
LEARNING = ("H41", "H43")
TPP = ("H21", "H22", "H26")


def split(datasets: list[str]) -> dict[str, tuple[list[str], list[str]]]:
    """Per stream: (first half of its dates, second half), calendar order."""
    plan = {}
    for s in sorted({CM.stream_of(d) for d in datasets}):
        ds = sorted((d for d in datasets if CM.stream_of(d) == s), key=CM.date_of)
        k = len(ds) // 2
        plan[s] = (ds[:k], ds[k:])
    return plan


def explore_datasets(root: Path, streams: list[str], *, acquired: set[str] | None = None) -> list[str]:
    return CM.pool_datasets(root, "explore", streams, acquired=acquired)


def _available(prep: dict) -> dict[str, str]:
    return {d: r["cache"] for d, r in prep.items() if r["status"] == "AVAILABLE"}


def _notional(root: Path, stream: str) -> float:
    prot = json.loads((Path(root) / "configs/v1/protocol.json").read_text())
    return float(prot["carried_from_v09"]["mandates"]["classes"]["medium"]["notional_usd"][stream.split(":")[1]])


def _finish(ctx: CM.Context, out: Path, analysis: str, plan: dict, units: dict, t0: float, seed: int,
            extra: dict | None = None) -> dict:
    res = {"plan": plan, "units": units, "clusters": {h: CM.cluster_values(v) for h, v in units.items()},
           "compute_hours": (time.time() - t0) / 3600, **(extra or {})}
    info = CM.finalize(ctx, out, analysis=analysis, config={"plan": plan, "seed": seed, "split": "half per stream"},
                       result=res)
    return {**info, "result": res}


# ---------------------------------------------------------------------------------------------------- realism
def gate_of(row: dict) -> dict:
    """Per-unit gate: execution-aware = the registered gate, distribution-only = its marginal-only variant; a
    generator is accepted when every execution capability is ACCEPTABLE (the H28 rule)."""
    from ...realism import gate as GT

    def ok(st: dict) -> bool:
        return all(st.get(c) == "ACCEPTABLE" for c in GT.EXECUTION)
    return {"execution": {g: ok(st) for g, st in row.get("decisions", {}).items()},
            "distribution": {g: ok(st) for g, st in row.get("marginal", {}).items()},
            "h28_accepted": row.get("preselected") if row.get("H28") == 1.0 else None}


def realism(ctx: CM.Context, out: Path, *, datasets: list[str], seed: int, workers: int = 2) -> dict:
    from .realism_hub import fold
    t0 = time.time()
    mp = _available(ctx.prepare(datasets, use="realism-v1 pilot (F4/F5 generators, realism gate)", workers=workers))
    plan = split([d for d in datasets if d in mp])
    with ProcessPoolExecutor(workers) as ex:
        futs = {d: ex.submit(fold, d, mp[d], [mp[x] for x in tr], seed) for tr, te in plan.values() for d in te}
        rows = {d: f.result() for d, f in futs.items()}
    units = {h: {d: rows[d].get(h) for d in rows} for h in REALISM}
    gates = {d: gate_of(r) for d, r in rows.items()}
    return _finish(ctx, out, "realism-v1-pilot", plan, units, t0, seed, {
        "gate_by_unit": gates, "preselected": {d: r.get("preselected") for d, r in rows.items()},
        "sde_diverged_paths": {d: r.get("sde_diverged_paths") for d, r in rows.items()},
        "label": "F4/F5 synthetic generators against F0 observed windows"})


# --------------------------------------------------------------------------------------------- reconstruction
def _bounds_task(dataset: str, cache: str, root: str, keys: list[str], combos: list, notionals: dict) -> dict:
    from .v09_adapter import call
    return call("lob.v09.studies.bounds:day_task", {dataset: cache}, dataset_id=dataset, use="v1", design="v1",
                root=root, combos_=combos, assumption_keys=keys, notionals=notionals)


def reconstruction(ctx: CM.Context, out: Path, *, datasets: list[str], seed: int, workers: int = 2) -> dict:
    from . import reconstruction_hub as RH
    t0 = time.time()
    prot = json.loads((ctx.root / "configs/v1/protocol.json").read_text())
    carried = prot["carried_from_v09"]
    concl = carried["conclusions"]
    notionals = {k: v["notional_usd"] for k, v in carried["mandates"]["classes"].items()}
    combos = sorted({(c[k], c["mandate"]) for c in concl.values() for k in ("treatment", "control")})
    mp = _available(ctx.prepare(datasets, use="reconstruction-v1 pilot (H14 H17 H18 H27 H42)", workers=workers))
    plan = split([d for d in datasets if d in mp])
    units: dict[str, dict] = {h: {} for h in RECONSTRUCTION}
    extra: dict = {"h_max": {}, "forgetting": {}}
    with ProcessPoolExecutor(workers) as ex:
        hm = {s: ex.submit(RH.h_max, [mp[x] for x in tr]) for s, (tr, te) in plan.items()}
        hm = {s: f.result() for s, f in hm.items()}
        jobs = {}
        for s, (tr, te) in plan.items():
            tp = [mp[x] for x in tr]
            extra["h_max"][s] = hm[s]
            jobs[("H42", s)] = ex.submit(RH.h42, [mp[d] for d in te], tp)
            for d in te:
                jobs[("H14", d)] = ex.submit(RH.h14, mp[d], tp, seed=seed)
                jobs[("H17", d)] = ex.submit(RH.h17, mp[d], tp, hm=hm[s])
                jobs[("H27", d)] = ex.submit(RH.h27, mp[d], tp)
                jobs[("b0", d)] = ex.submit(_bounds_task, d, mp[d], str(ctx.root), RH.hidden_keys(0.5), combos,
                                            notionals)
                jobs[("bh", d)] = ex.submit(_bounds_task, d, mp[d], str(ctx.root), RH.hidden_keys(hm[s]["upper"]),
                                            combos, notionals)
        got = {k: f.result() for k, f in jobs.items()}
    for s, (tr, te) in plan.items():
        r42 = got[("H42", s)]
        units["H42"].update(dict(zip(te, r42["H42"])))
        extra["forgetting"][s] = {"forgetting": r42["forgetting"], "ok": r42["forgetting_ok"]}
        for d in te:
            for h in ("H14", "H17", "H27"):
                units[h][d] = got[(h, d)].get(h)
            units["H18"][d] = RH.h18(got[("b0", d)], got[("bh", d)], concl)["H18"]
    return _finish(ctx, out, "reconstruction-v1-pilot", plan, units, t0, seed, extra)


# --------------------------------------------------------------------------------------------------- learning
def learning(ctx: CM.Context, out: Path, *, datasets: list[str], f2_central: dict[str, dict], seed: int,
             workers: int = 2) -> dict:
    from . import learning_hub as LH
    t0 = time.time()
    mp = _available(ctx.prepare(datasets, use="learning-v1 pilot (H41 H43)", workers=workers))
    plan = split([d for d in datasets if d in mp])
    units: dict[str, dict] = {h: {} for h in LEARNING}
    with ProcessPoolExecutor(workers) as ex:
        jobs = {}
        for s, (tr, te) in plan.items():
            n = _notional(ctx.root, s)
            tp = [mp[x] for x in tr]
            tc = [f2_central[x] for x in tr if x in f2_central]
            for d in te:
                jobs[("H41", d)] = ex.submit(LH.h41, mp[d], tp, seed=seed, notional=n)
                if d in f2_central:
                    jobs[("H43", d)] = ex.submit(LH.h43, f2_central[d], tc, tp, seed=seed, notional=n)
        for (h, d), f in jobs.items():
            units[h][d] = f.result().get(h)
    return _finish(ctx, out, "learning-v1-pilot", plan, units, t0, seed,
                   {"label": "F4 synthetic outcomes and F2 bounded regret; never historical fills"})


# -------------------------------------------------------------------------------------------------------- mbo
def mbo(ctx: CM.Context, out: Path, *, seed: int = 0) -> dict:
    """H15 on every declared ``mbo_explore`` (pair, day); each read is ledgered first."""
    from . import mbo_hub as MH
    t0 = time.time()
    state = ctx.ws.state()
    days = sorted(ds for ds, p in state.fresh.items() if p.get("pool") == "mbo_explore")
    units, rows = {"H15": {}}, {}
    for ds in days:
        p = state.fresh[ds]
        pair = p["stream"].split(":")[1]
        D.record_access(ctx.ws, ds, namespace="explore", stage="parsed", use="mbo-v1 pilot (H15)",
                        reason=f"mbo-v1 pilot (H15): capture segments of {ds}")
        ctx.read[ds] = "explore"
        rows[ds] = MH.h15(MH.day_events(ctx.root, pair, p["date"]))
        units["H15"][ds] = rows[ds].get("H15")
    plan = {"mbo_explore": days}
    return _finish(ctx, out, "mbo-v1-pilot", plan, units, t0, seed,
                   {"rows": {d: {k: v for k, v in r.items() if k != "H15"} for d, r in rows.items()}})


# ---------------------------------------------------------------------------------------------------- records
def records(root: Path, results: list[dict], *, capabilities: dict[str, bool] | None = None) -> dict[str, dict]:
    """One pilot record per pilot-path candidate from the union of the pilot runs (registered streams only)."""
    cands = CM.candidates(root)
    units: dict[str, dict] = {}
    hours: dict[str, float] = {}
    runs: dict[str, list[str]] = {}
    for r in results:
        res = r["result"]
        n = sum(len(v) for v in res["units"].values()) or 1
        for h, v in res["units"].items():
            units.setdefault(h, {}).update(v)
            hours[h] = hours.get(h, 0.0) + res.get("compute_hours", 0.0) * len(v) / n
            runs.setdefault(h, []).append(r["run"])
    out = {}
    for hid, h in cands.items():
        if h["promotion"] != "pilot" or hid not in units:
            continue
        streams = {s.lower() for s in h["streams"]}                 # MBO streams are registered lower case
        mine = {d: v for d, v in units[hid].items() if CM.stream_of(d).lower() in streams}
        rec = CM.pilot_record(mine, threshold=h["threshold"] if h["threshold"] is not None else 0.0,
                              compute_hours=hours[hid],
                              capabilities_ok=(capabilities or {}).get(hid, True))
        rec["compute_hours_per_cluster"] = hours[hid] / max(rec["clusters"], 1)
        rec["runs"] = runs[hid]
        out[hid] = rec
    return out


__all__ = ["split", "explore_datasets", "gate_of", "realism", "reconstruction", "learning", "mbo", "records",
           "REALISM", "RECONSTRUCTION", "LEARNING", "TPP"]
