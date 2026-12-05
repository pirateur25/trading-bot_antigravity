"""Unit tests for Phase 0 Point-in-Time archive, 48h OI baseline, CEX delistings & 14-day gate."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

import pytest

from alpha_event_committee.config.governance import verify_and_load_preregistration
from alpha_event_committee.ingest.crypto_watcher import (
    CryptoEventWatcher,
    PerpMarketSnapshot,
    extract_hl_mentioned_coins,
)
from alpha_event_committee.ingest.http_client import RateLimitedHTTPClient
from alpha_event_committee.storage.db import CommitteeDB
from alpha_event_committee.storage.pit_archive import (
    append_hl_snapshot_jsonl,
    append_raw_events_jsonl,
    compute_oi_change_48h,
    sync_jsonl_to_sqlite,
    update_collector_health,
)


def test_jsonl_append_dedup_and_sqlite_rebuild(tmp_path: Path) -> None:
    jsonl = tmp_path / "pit_raw_events.jsonl"
    ev = {
        "event_id": "id-1",
        "niche": "US_SPECIAL_SITUATION",
        "source_type": "DEFM14A",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1/doc.htm",
        "entity_ticker": "0000000001",
        "published_utc": "2026-12-04T15:00:00Z",
        "ingested_utc": "2026-12-04T15:01:00Z",
        "raw_text": "All-cash merger.",
        "metadata": {"event_subtype": "CASH_MERGER"},
    }
    assert append_raw_events_jsonl(jsonl, [ev, ev]) == 1
    assert append_raw_events_jsonl(jsonl, [ev]) == 0

    with CommitteeDB(tmp_path / "rebuilt.sqlite3") as db:
        assert sync_jsonl_to_sqlite(jsonl, db) == 1
        assert db.count_raw_events("US_SPECIAL_SITUATION") == 1
        assert sync_jsonl_to_sqlite(jsonl, db) == 0


def test_hl_snapshot_48h_oi_change_for_anti_squeeze(tmp_path: Path) -> None:
    hl_jsonl = tmp_path / "pit_hl_snapshots.jsonl"
    t0 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    perps_t0 = {
        "APT": PerpMarketSnapshot("APT", 8.0, 12_000_000.0, 4_000_000.0, 0.00001),
        "TINY": PerpMarketSnapshot("TINY", 0.5, 100_000.0, 50_000.0, 0.00001),  # filtered out (<500k vol)
    }
    saved = append_hl_snapshot_jsonl(hl_jsonl, perps_t0, snapshot_utc=t0.strftime("%Y-%m-%dT%H:%M:%SZ"))
    assert saved == 1

    # Exactly 48h later: OI jumped from $4M to $6M (+50% > 40% anti-squeeze threshold!)
    t_48h = t0 + timedelta(hours=48)
    chg = compute_oi_change_48h(hl_jsonl, "APT", current_oi_usd=6_000_000.0, now_utc=t_48h)
    assert chg == pytest.approx(0.50, abs=1e-6)

    # Only 12h later: outside [42h, 54h] window -> returns None
    assert compute_oi_change_48h(hl_jsonl, "APT", current_oi_usd=6_000_000.0, now_utc=t0 + timedelta(hours=12)) is None


def test_cex_delisting_parser_and_hl_cross_join(tmp_path: Path) -> None:
    prereg = verify_and_load_preregistration()
    assert extract_hl_mentioned_coins("Delisting of ETCUSD, APTUSD & OPUSD Perpetuals", {"ETC", "APT", "OP", "BTC"}) == [
        "ETC",
        "APT",
        "OP",
    ]

    def transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        if "hyperliquid" in url:
            return json.dumps([
                {"universe": [{"name": "APT"}]},
                [{"markPx": "8.0", "openInterest": "500000", "dayNtlVlm": "20000000", "funding": "-0.00002"}],
            ]).encode("utf-8")
        if "llama.fi" in url:
            return json.dumps({"protocols": []}).encode("utf-8")
        if "snapshot.org" in url:
            return json.dumps({"data": {"proposals": []}}).encode("utf-8")
        if "okx.com" in url:
            return json.dumps({
                "code": "0",
                "data": [{
                    "details": [{
                        "title": "OKX to delist APT perpetual margin pair",
                        "url": "https://www.okx.com/en-eu/help/okx-to-delist-apt",
                        "pTime": "1796112000000",
                    }]
                }],
            }).encode("utf-8")
        if "bybit.com" in url:
            return json.dumps({
                "retCode": 0,
                "result": {
                    "list": [{
                        "title": "Bybit to Delist APTUSD Inverse Contract",
                        "description": "Scheduled delisting notice.",
                        "url": "https://announcements.bybit.com/en-US/article/delist-apt/",
                        "publishTime": 1796112003000,
                    }]
                },
            }).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    cw = CryptoEventWatcher(prereg, http_client=RateLimitedHTTPClient(rate_per_sec=100.0, transport=transport))
    with CommitteeDB(":memory:") as db:
        res = cw.collect_into_db(db, include_cex_delistings=True)
        assert res["cex_notices_scanned"] == 2
        assert res["cex_inserted_new"] == 2
        assert res["rejected_provenance"] == 0
        assert db.count_raw_events("CRYPTO_SUPPLY_SHOCK") == 2


def test_phase0_14_day_health_gate(tmp_path: Path) -> None:
    health_file = tmp_path / "collector_health.json"
    start = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)

    # Simulate clean 4-hourly runs over 14 distinct UTC days (max_gap = 4h <= 12h)
    state = {}
    for step in range(14 * 6):
        ts = (start + timedelta(hours=4 * step)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state = update_collector_health(
            health_file,
            run_utc=ts,
            run_ok=True,
            errors=[],
            niche_totals={"US_SPECIAL_SITUATION": 50, "CRYPTO_DAO_GOV": 5, "CRYPTO_SUPPLY_SHOCK": 10},
            hl_snapshots_count=step + 1,
        )
        if len(state["utc_days_collected"]) < 14:
            assert state["phase0_14d_ready"] is False

    assert len(state["utc_days_collected"]) == 14
    assert state["max_gap_hours"] == pytest.approx(4.0)
    assert state["phase0_14d_ready"] is True

    # A 20-hour outage gap breaches the 12h continuity requirement -> ready turns False
    outage_ts = (start + timedelta(hours=4 * (14 * 6) + 20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    state_gap = update_collector_health(
        health_file,
        run_utc=outage_ts,
        run_ok=True,
        errors=[],
        niche_totals={"US_SPECIAL_SITUATION": 50, "CRYPTO_DAO_GOV": 5, "CRYPTO_SUPPLY_SHOCK": 10},
        hl_snapshots_count=100,
    )
    assert state_gap["max_gap_hours"] >= 20.0
    assert state_gap["phase0_14d_ready"] is False

