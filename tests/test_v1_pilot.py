"""v1 exploratory pilot plumbing: per-stream split, per-unit realism gate and pilot records."""
import pytest

from lob.v1.realism import gate as GT
from lob.v1.research.studies import pilot as PL


def test_pilot_split_is_per_stream_and_chronological():
    ds = [f"bybit-linear-{s}-2025-09-{d:02d}" for s in ("btcusdt", "ethusdt") for d in (9, 2, 5, 7)]
    plan = PL.split(ds)
    assert plan["bybit-linear:BTCUSDT"] == (["bybit-linear-btcusdt-2025-09-02", "bybit-linear-btcusdt-2025-09-05"],
                                            ["bybit-linear-btcusdt-2025-09-07", "bybit-linear-btcusdt-2025-09-09"])
    assert set(plan) == {"bybit-linear:BTCUSDT", "bybit-linear:ETHUSDT"}


def test_pilot_gate_requires_every_execution_capability():
    ok = {c: "ACCEPTABLE" for c in GT.EXECUTION}
    bad = {**ok, GT.EXECUTION[0]: "PARTIAL"}
    row = {"decisions": {"hawkes": ok, "poisson": bad}, "marginal": {"hawkes": ok, "poisson": ok},
           "preselected": "hawkes", "H28": 1.0}
    g = PL.gate_of(row)
    assert g["execution"] == {"hawkes": True, "poisson": False}
    assert g["distribution"] == {"hawkes": True, "poisson": True} and g["h28_accepted"] == "hawkes"
    assert PL.gate_of({**row, "H28": 0.0})["h28_accepted"] is None


def test_pilot_records_filter_registered_streams_and_split_compute(tmp_path):
    import json
    (tmp_path / "configs/v1").mkdir(parents=True)
    (tmp_path / "configs/v1/hypotheses-candidates.json").write_text(json.dumps({"hypotheses": [
        {"id": "H15", "promotion": "pilot", "threshold": 0.1, "streams": ["bitstamp-exchange:btcusd"]},
        {"id": "H14", "promotion": "pilot", "threshold": 0.005, "streams": ["bybit-linear:BTCUSDT"]},
        {"id": "H1", "promotion": "direct_replication", "threshold": 0.02, "streams": ["bybit-linear:BTCUSDT"]}]}))
    runs = [{"run": "r1", "result": {"compute_hours": 2.0, "units": {
        "H14": {"bybit-linear-btcusdt-2025-09-02": 0.1, "bybit-linear-btcusdt-2025-09-03": 0.3,
                "bybit-linear-solusdt-2025-09-02": 9.0},
        "H1": {"bybit-linear-btcusdt-2025-09-02": 1.0}}}},
            {"run": "r2", "result": {"compute_hours": 1.0, "units": {
                "H15": {"bitstamp-exchange-btcusd-2026-10-28": 0.4, "bitstamp-exchange-btcusd-2026-10-29": 0.5}}}}]
    rec = PL.records(tmp_path, runs)
    assert set(rec) == {"H14", "H15"}                                     # direct replications have no pilot record
    assert rec["H14"]["clusters"] == 2 and rec["H14"]["mean"] == pytest.approx(0.2)    # SOL is not registered
    assert rec["H15"]["clusters"] == 2 and rec["H15"]["runs"] == ["r2"]
    assert rec["H14"]["compute_hours"] == pytest.approx(2.0 * 3 / 4)
