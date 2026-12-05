"""Unit tests for preregistration SHA-256 governance and SQLite WAL storage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alpha_event_committee.config.governance import (
    PreregistrationIntegrityError,
    seal_preregistration,
    verify_and_load_preregistration,
)
from alpha_event_committee.storage.db import CommitteeDB


def test_preregistration_seal_passes_and_detects_tampering(tmp_path: Path) -> None:
    cfg_path = tmp_path / "prereg.json"
    seal_path = tmp_path / "prereg.sha256"
    cfg_path.write_text(json.dumps({"hurdle": 0.015, "k": 5}), encoding="utf-8")

    digest = seal_preregistration(cfg_path, seal_path)
    assert len(digest) == 64

    loaded = verify_and_load_preregistration(cfg_path, seal_path)
    assert loaded["hurdle"] == 0.015
    assert loaded["_prereg_sha256"] == digest

    # Tamper parameter silently -> must fail startup check!
    cfg_path.write_text(json.dumps({"hurdle": 0.005, "k": 5}), encoding="utf-8")
    with pytest.raises(PreregistrationIntegrityError):
        verify_and_load_preregistration(cfg_path, seal_path)


def test_real_repo_preregistration_is_sealed_and_valid() -> None:
    cfg = verify_and_load_preregistration()
    assert cfg["project"] == "alpha_event_committee"
    assert cfg["non_negotiables"]["emergency_fund_eur_untouchable"] == 1800.0
    assert cfg["non_negotiables"]["monthly_llm_budget_cap_usd"] == 8.0
    assert cfg["non_negotiables"]["default_execution_mode"] == "SHADOW"


def test_sqlite_wal_raw_events_and_t1_settled_cash(tmp_path: Path) -> None:
    db_file = tmp_path / "committee.sqlite3"
    with CommitteeDB(db_file) as db:
        mode = db.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        # Idempotent Point-in-Time raw event insertion
        inserted_1 = db.insert_raw_event(
            event_id="evt-001",
            niche="US_SPECIAL_SITUATION",
            source_type="SC TO-T",
            source_url="https://www.sec.gov/Archives/edgar/data/123/doc.htm",
            entity_ticker="ACME",
            published_utc="2026-12-04T14:00:00Z",
            raw_text="Cash tender offer at $10.00 per share.",
        )
        inserted_2 = db.insert_raw_event(
            event_id="evt-001",
            niche="US_SPECIAL_SITUATION",
            source_type="SC TO-T",
            source_url="https://www.sec.gov/Archives/edgar/data/123/doc.htm",
            entity_ticker="ACME",
            published_utc="2026-12-04T14:00:00Z",
            raw_text="Duplicate ignored.",
        )
        assert inserted_1 is True
        assert inserted_2 is False
        assert db.count_raw_events("US_SPECIAL_SITUATION") == 1

        # T+1 Settled cash ledger (IBKR Cash Account GFV prevention)
        db.add_cash_entry(
            broker="IBKR_IRELAND_CASH",
            tx_type="DEPOSIT",
            amount_usd=1000.0,
            trade_date="2026-12-01",
            settle_date="2026-12-01",
        )
        db.add_cash_entry(
            broker="IBKR_IRELAND_CASH",
            tx_type="BUY",
            amount_usd=-250.35,
            trade_date="2026-12-04",
            settle_date="2026-12-07",
        )
        db.add_cash_entry(
            broker="IBKR_IRELAND_CASH",
            tx_type="SELL",
            amount_usd=260.00,
            trade_date="2026-12-04",
            settle_date="2026-12-07",
        )
        # On trade date 2026-12-04: BUY already deducted from settled; SELL proceeds are UNSETTLED
        bal_t0 = db.get_cash_balances("IBKR_IRELAND_CASH", "2026-12-04")
        assert bal_t0["settled_cash_usd"] == pytest.approx(749.65)
        assert bal_t0["unsettled_cash_usd"] == pytest.approx(260.00)
        assert bal_t0["total_cash_usd"] == pytest.approx(1009.65)

        # On settle date 2026-12-07 (next US business day after Friday Dec 4): proceeds settled!
        bal_t1 = db.get_cash_balances("IBKR_IRELAND_CASH", "2026-12-07")
        assert bal_t1["settled_cash_usd"] == pytest.approx(1009.65)
        assert bal_t1["unsettled_cash_usd"] == pytest.approx(0.0)

