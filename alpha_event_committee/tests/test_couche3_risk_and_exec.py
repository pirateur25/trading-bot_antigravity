"""Unit tests for Layer 3 Quant Engine, Watchdog (FARSIGHT crash -15%), and Broker Adapters."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from alpha_event_committee.execution.base import (
    LIVE_UNLOCK_ENV,
    LIVE_UNLOCK_VALUE,
    ExecutionMode,
    LiveExecutionLockedError,
)
from alpha_event_committee.execution.hl_adapter import HyperliquidIsolatedAdapter
from alpha_event_committee.execution.ibkr_adapter import IBKRCashAdapter
from alpha_event_committee.risk.quant_engine import (
    compute_binary_kelly,
    compute_ma_stress_loss,
    evaluate_trade_decision,
)
from alpha_event_committee.risk.watchdog import MANUAL_UNLOCK_TOKEN, EquityWatchdog
from alpha_event_committee.storage.db import CommitteeDB


def test_quant_engine_epistemic_veto_and_abstain() -> None:
    # |p1 - p2| = 0.20 > 0.15 -> strict epistemic veto
    d = evaluate_trade_decision(
        niche="US_SPECIAL_SITUATION",
        side="LONG",
        p1=0.95,
        p2=0.75,
        abstain_1=False,
        abstain_2=False,
        p_ref=0.89,
        n_cal=60,
        g_net=0.06,
        l_stress=0.20,
        c_rt=0.0068,
        capital_usd=1000.0,
    )
    assert d.decision == "NO_TRADE"
    assert d.veto_reason is not None and d.veto_reason.startswith("EPISTEMIC_VETO")

    # Forecaster abstain -> NO_TRADE
    d2 = evaluate_trade_decision(
        niche="US_SPECIAL_SITUATION",
        side="LONG",
        p1=0.92,
        p2=0.91,
        abstain_1=False,
        abstain_2=True,
        p_ref=0.89,
        n_cal=60,
        g_net=0.06,
        l_stress=0.20,
        c_rt=0.0068,
        capital_usd=1000.0,
    )
    assert d2.decision == "NO_TRADE"
    assert d2.veto_reason == "FORECASTER_ABSTAIN"


def test_quant_engine_ma_negative_skew_kelly_capping_and_floor() -> None:
    # PDF p.10 stress scenario: +4.5% gain vs -25% loss; even at p=0.94 Full Kelly is 242.7%
    kf_stress = compute_binary_kelly(0.94, 0.045, 0.25)
    assert kf_stress == pytest.approx(2.426667, rel=1e-3)

    # Layer 3 MUST cap IBKR Cash position at 25% ($250 on $1000) via Quarter-Kelly + hard cap
    d = evaluate_trade_decision(
        niche="US_SPECIAL_SITUATION",
        side="LONG",
        p1=0.96,
        p2=0.94,
        abstain_1=False,
        abstain_2=False,
        p_ref=0.92,
        n_cal=80,
        g_net=0.06,
        l_stress=0.20,
        c_rt=0.0068,
        capital_usd=1000.0,
        settled_cash_usd=500.0,
    )
    assert d.decision == "TRADE"
    assert d.target_notional_usd == 250.0

    # Short forbidden on IBKR Cash Account
    d_short = evaluate_trade_decision(
        niche="US_SPECIAL_SITUATION",
        side="SHORT",
        p1=0.95,
        p2=0.94,
        abstain_1=False,
        abstain_2=False,
        p_ref=0.89,
        n_cal=80,
        g_net=0.06,
        l_stress=0.20,
        c_rt=0.0068,
        capital_usd=1000.0,
    )
    assert d_short.decision == "NO_TRADE"
    assert d_short.veto_reason == "SHORT_FORBIDDEN_IBKR_CASH_ACCOUNT"

    # M&A stress loss helper (+20% margin)
    assert compute_ma_stress_loss(12.0, 10.0) == pytest.approx(0.20)


def test_quant_engine_crypto_native_sl_and_directional_cap() -> None:
    d = evaluate_trade_decision(
        niche="CRYPTO_DAO_GOV",
        side="LONG",
        p1=0.88,
        p2=0.85,
        abstain_1=False,
        abstain_2=False,
        p_ref=0.844,
        n_cal=60,
        g_net=0.10,
        l_stress=0.12,
        c_rt=0.0013,
        capital_usd=1000.0,
        current_crypto_net_dir_pct=0.10,
    )
    assert d.decision == "TRADE"
    assert d.target_notional_usd <= 200.0
    assert d.stop_loss_pct is not None
    # Max loss at native stop must never exceed 2.0% of total capital ($20)
    assert d.target_notional_usd * d.stop_loss_pct <= 20.01

    # Exceeding +40% net directional exposure -> veto
    d_cap = evaluate_trade_decision(
        niche="CRYPTO_DAO_GOV",
        side="LONG",
        p1=0.88,
        p2=0.85,
        abstain_1=False,
        abstain_2=False,
        p_ref=0.844,
        n_cal=60,
        g_net=0.10,
        l_stress=0.12,
        c_rt=0.0013,
        capital_usd=1000.0,
        current_crypto_net_dir_pct=0.30,
    )
    assert d_cap.decision == "NO_TRADE"
    assert d_cap.veto_reason == "CRYPTO_NET_DIRECTIONAL_CAP_40PCT"


def test_watchdog_farsight_crash_minus_15pct_without_llm() -> None:
    t0 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    with CommitteeDB(":memory:") as db:
        wd = EquityWatchdog(db)
        s0 = wd.update(1000.0, now_utc=t0)
        assert s0.status == "OK" and s0.allow_new_entry is True

        # -3.5% intraday drop -> FREEZE_24H
        s1 = wd.update(965.0, now_utc=t0 + timedelta(minutes=15))
        assert s1.status == "FREEZE_24H"
        assert s1.allow_new_entry is False
        assert s1.should_close_derivatives is False

        # -15% flash crash -> KILL_SWITCH_GLOBAL immediately without LLM
        s2 = wd.update(850.0, now_utc=t0 + timedelta(minutes=30))
        assert s2.status == "KILL_SWITCH_GLOBAL"
        assert s2.allow_new_entry is False
        assert s2.allow_live_execution is False
        assert s2.should_close_derivatives is True

        # Remains sticky even if equity rebounds before manual reset
        s3 = wd.update(1050.0, now_utc=t0 + timedelta(days=2))
        assert s3.status == "KILL_SWITCH_GLOBAL"

        # Bad reset token rejected
        with pytest.raises(PermissionError):
            wd.manual_reset(1050.0, confirm_token="WRONG")

        # Explicit manual reset restores OK
        wd.manual_reset(1050.0, confirm_token=MANUAL_UNLOCK_TOKEN, now_utc=t0 + timedelta(days=2))
        s4 = wd.update(1050.0, now_utc=t0 + timedelta(days=2, minutes=1))
        assert s4.status == "OK" and s4.allow_live_execution is True


def test_adapters_double_lock_gfv_guard_and_v3_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Hyperliquid isolation: forbids using A_Crypto3_H4 V3 main address
    with pytest.raises(ValueError, match="ISOLATION VIOLATION"):
        HyperliquidIsolatedAdapter(
            subaccount_address="0xV3MainAccount",
            forbidden_v3_main_address="0xv3mainaccount",
        )

    # 2. Hyperliquid requires valid native SL and double-lock for LIVE
    hl_shadow = HyperliquidIsolatedAdapter(mode=ExecutionMode.SHADOW)
    bad_sl = hl_shadow.place_isolated_order_with_native_sl(
        coin="ARB", side="LONG", notional_usd=150.0, limit_price=1.0, stop_loss_pct=0.0
    )
    assert bad_sl.status == "REJECTED"

    ok_sl = hl_shadow.place_isolated_order_with_native_sl(
        coin="ARB", side="SHORT", notional_usd=150.0, limit_price=1.0, stop_loss_pct=0.10
    )
    assert ok_sl.status == "SIMULATED_SHADOW"
    assert ok_sl.stop_loss_price == pytest.approx(1.10)

    monkeypatch.delenv(LIVE_UNLOCK_ENV, raising=False)
    hl_live = HyperliquidIsolatedAdapter(mode=ExecutionMode.LIVE, subaccount_address="0xSub", confirm_live=True)
    with pytest.raises(LiveExecutionLockedError):
        hl_live.place_isolated_order_with_native_sl(
            coin="ARB", side="LONG", notional_usd=150.0, limit_price=1.0, stop_loss_pct=0.10
        )

    # 3. IBKR Cash Adapter GFV guard in SHADOW mode
    with CommitteeDB(":memory:") as db:
        db.add_cash_entry(
            broker="IBKR_IRELAND_CASH",
            tx_type="DEPOSIT",
            amount_usd=300.0,
            trade_date="2026-12-01",
            settle_date="2026-12-01",
        )
        ibkr = IBKRCashAdapter(db, mode=ExecutionMode.SHADOW)
        r1 = ibkr.place_limit_buy(
            symbol="TMI", notional_usd=250.0, limit_price=10.0, trade_date="2026-12-04", event_id="e1"
        )
        assert r1.status == "SIMULATED_SHADOW"

        # Sell same day -> proceeds unsettled until Monday Dec 7 -> second buy on Dec 4 MUST be rejected (GFV)
        settle = ibkr.record_sell_proceeds(proceeds_usd=260.0, trade_date="2026-12-04", event_id="e1")
        assert settle == "2026-12-07"
        r2 = ibkr.place_limit_buy(
            symbol="XYZ", notional_usd=250.0, limit_price=10.0, trade_date="2026-12-04", event_id="e2"
        )
        assert r2.status == "REJECTED"
        assert "GFV_GUARD" in r2.note

        # On Monday Dec 7 (T+1 business day), proceeds are settled -> buy succeeds
        r3 = ibkr.place_limit_buy(
            symbol="XYZ", notional_usd=250.0, limit_price=10.0, trade_date="2026-12-07", event_id="e2"
        )
        assert r3.status == "SIMULATED_SHADOW"

