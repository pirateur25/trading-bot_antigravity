"""Unit tests for HyroTrader A_Crypto3_H4 Top-20 presets, risk caps, M15 Watchdog & BloFin client."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pytest

from hyro_acrypto3_bot.blofin_client import BloFinV1Client, InstrumentSpec, round_step
from hyro_acrypto3_bot.config import PRESETS, hl_coin_to_blofin_inst, leverage_for_coin
from hyro_acrypto3_bot.prop_risk import (
    apply_rebalance_buffer,
    build_endgame_btc_microtrade,
    compute_target_vol,
    evaluate_m15_watchdog,
    evaluate_veto_rouge,
    rollover_utc_day_state,
    scale_and_cap_weights,
    should_run_endgame_microtrade,
)
from hyro_acrypto3_bot.signal_engine import compute_acrypto3_unit_weights


def test_presets_and_symbol_mapping() -> None:
    assert "CFG_2B_OPTIMAL_2STEP_P1" in PRESETS
    assert "CFG_4A_FUNDED_2STEP_14" in PRESETS
    assert PRESETS["CFG_4A_FUNDED_2STEP_14"].sigma_base == 0.14
    assert PRESETS["CFG_4A_FUNDED_2STEP_14"].payout_trigger == 0.0485
    assert hl_coin_to_blofin_inst("kPEPE") == "PEPE-USDT"
    assert hl_coin_to_blofin_inst("BTC") == "BTC-USDT"


def test_target_vol_laws_and_cruise_mode() -> None:
    p1 = PRESETS["CFG_2B_OPTIMAL_2STEP_P1"]
    # Drawdown reduces target vol cleanly
    v_ok = compute_target_vol(p1, eq_rel=0.0, counted_rel=0.0, r_norm=0.5, qual_days=1)
    v_dd = compute_target_vol(p1, eq_rel=-0.06, counted_rel=0.0, r_norm=0.5, qual_days=1)
    assert v_dd < v_ok

    # Cruise mode (5% vol) once target reached but qualifying days < 4
    v_cruise = compute_target_vol(p1, eq_rel=0.105, counted_rel=0.101, r_norm=0.8, qual_days=2)
    assert v_cruise == pytest.approx(0.05)

    # Funded payout taper near +4.85%
    pf = PRESETS["CFG_4A_FUNDED_2STEP_14"]
    v_mid = compute_target_vol(pf, eq_rel=0.01, counted_rel=0.0, r_norm=0.5, qual_days=0)
    v_near_pay = compute_target_vol(pf, eq_rel=0.047, counted_rel=0.0, r_norm=0.5, qual_days=0)
    assert v_near_pay < v_mid


def test_hyro_caps_meme_limit_and_rebalance_buffer() -> None:
    preset = PRESETS["CFG_2B_OPTIMAL_2STEP_P1"]
    w_unit = {
        "BTC": 0.40,
        "ETH": 0.40,
        "SOL": 0.30,
        "kPEPE": 0.25,  # meme coin MUST be capped at <= 4.5% (HyroTrader 5% rule!)
        "DOGE": -0.20,  # meme coin MUST be capped at <= 4.5%
    }
    w = scale_and_cap_weights(w_unit, port_vol_ann=0.20, target_vol_ann=0.50, preset=preset)
    assert abs(w.get("kPEPE", 0.0)) <= 0.045 + 1e-6
    assert abs(w.get("DOGE", 0.0)) <= 0.045 + 1e-6
    assert abs(sum(w.values())) <= preset.net_cap + 1e-6
    assert sum(abs(v) for v in w.values()) <= preset.gross_cap + 1e-6

    # Rebalance buffer 15%: small 8% drift kept unchanged; large 30% drift updated; side flip updated
    buf = apply_rebalance_buffer(
        target_weights={"BTC": 0.20, "ETH": 0.20, "SOL": -0.10},
        current_weights={"BTC": 0.19, "ETH": 0.12, "SOL": 0.08},
        buffer_frac=0.15,
    )
    assert buf["BTC"] == 0.19   # kept (delta 5% < 15%)
    assert buf["ETH"] == 0.20   # rebalanced (delta 40% >= 15%)
    assert buf["SOL"] == -0.10  # side flip always rebalanced


def test_m15_watchdog_all_hyro_rules() -> None:
    p_eval = PRESETS["CFG_2B_OPTIMAL_2STEP_P1"]  # D_day=5%, D_max=10%, Target=10%

    # 1. Healthy
    a_ok = evaluate_m15_watchdog(p_eval, equity_usd=10050, initial_balance_usd=10000, day_start_equity_usd=10000)
    assert a_ok.action == "OK"

    # 2. Daily Soft-Trim at -2.75% (55% of 5% D_day)
    a_soft = evaluate_m15_watchdog(p_eval, equity_usd=9700, initial_balance_usd=10000, day_start_equity_usd=10000)
    assert a_soft.action == "SOFT_TRIM_50PCT"

    # 3. Daily Hard-Stop at -3.75% (75% of 5% D_day) -> flatten & lock day
    a_hard = evaluate_m15_watchdog(p_eval, equity_usd=9600, initial_balance_usd=10000, day_start_equity_usd=10000)
    assert a_hard.action == "HARD_FLATTEN_LOCK_DAY"
    assert a_hard.lock_trading_today is True

    # 4. Eval 40% Consistency Profit Cap -> Hard flatten at +3.7% on 10% target!
    a_prof = evaluate_m15_watchdog(p_eval, equity_usd=10380, initial_balance_usd=10000, day_start_equity_usd=10000)
    assert a_prof.action == "HARD_FLATTEN_PROFIT_CAP"
    assert a_prof.lock_trading_today is True

    # 5. Max DD Emergency Guard (-10% + 1.2% = -8.8%)
    a_max = evaluate_m15_watchdog(p_eval, equity_usd=9100, initial_balance_usd=10000, day_start_equity_usd=9200)
    assert a_max.action == "HARD_FLATTEN_LOCK_DAY"
    assert a_max.lock_until_manual_reset is True

    # 6. Funded Payout Trigger at +4.85% -> flatten & notify user to request payout!
    p_fund = PRESETS["CFG_4A_FUNDED_2STEP_14"]
    a_pay = evaluate_m15_watchdog(p_fund, equity_usd=10490, initial_balance_usd=10000, day_start_equity_usd=10300)
    assert a_pay.action == "FLATTEN_AND_REQUEST_PAYOUT"
    assert a_pay.lock_until_manual_reset is True


def test_utc_rollover_consistency_cap_and_blofin_signing() -> None:
    p_eval = PRESETS["CFG_2B_OPTIMAL_2STEP_P1"]
    state = {
        "current_utc_day": "2026-12-05",
        "day_start_equity": 10000.0,
        "counted_profit_rel": 0.0,
        "qualifying_days": 0,
        "day_locked": True,
        "soft_trimmed_today": True,
        "had_qualifying_exposure_today": True,
    }
    # Even if raw day profit was +5.5%, HyroTrader caps counted profit at 40% of 10% = +4.0%
    new_st = rollover_utc_day_state(
        state,
        current_equity=10550.0,
        initial_balance=10000.0,
        preset=p_eval,
        now_utc=datetime(2026, 12, 6, 0, 5, tzinfo=timezone.utc),
    )
    assert new_st["current_utc_day"] == "2026-12-06"
    assert new_st["counted_profit_rel"] == pytest.approx(0.04)
    assert new_st["qualifying_days"] == 1
    assert new_st["day_locked"] is False

    # BloFin signing & contract sizing check
    def mock_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        assert "instruments" in url
        return json.dumps({
            "code": "0",
            "data": [{
                "instId": "BTC-USDT",
                "state": "live",
                "contractValue": "0.001",
                "minSize": "1",
                "lotSize": "1",
                "tickSize": "0.1",
                "maxLeverage": "100",
            }],
        }).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=mock_transport)
    sig = cli.sign("/api/v1/account/balance", "GET", "1700000000000", "nonce-1", "")
    assert len(sig) > 20
    # $1,000 at $100,000 BTC = 0.01 BTC = 10 contracts (contractValue=0.001)
    assert cli.compute_contracts("BTC-USDT", 1000.0, 100000.0) == 10.0
    assert round_step(12.7, 1.0, "floor") == 12.0


def test_signal_engine_runs_cleanly_on_synthetic_panel() -> None:
    rng = np.random.default_rng(42)
    coins = ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "SUI", "ADA", "AVAX", "LINK"]
    d1 = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.03, size=(90, len(coins))), axis=0))
    h4 = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, size=(200, len(coins))), axis=0))
    fd = rng.normal(0.0003, 0.0005, size=(15, len(coins)))

    res = compute_acrypto3_unit_weights(d1, h4, fd, coins)
    assert len(res["w_unit"]) == len(coins)
    assert res["port_vol_ann"] > 0.05
    assert -1.0 <= res["regime"]["R_comp"] <= 1.0


def test_v3_truncated_browne_and_endgame_microtrade() -> None:
    p1 = PRESETS["CFG_V3_2STEP_P1"]
    p2 = PRESETS["CFG_V3_2STEP_P2"]
    assert p1.sigma_base == 0.21 and p2.sigma_base == 0.16
    assert p1.profit_hard_frac == 0.39 and p1.soft_dd_frac == 0.48 and p1.hard_dd_frac == 0.68

    # Concave contraction in drawdown & smooth landing near target
    v_start = compute_target_vol(p1, eq_rel=0.0, counted_rel=0.0, r_norm=0.5, qual_days=0)
    v_dd = compute_target_vol(p1, eq_rel=-0.05, counted_rel=-0.05, r_norm=0.5, qual_days=1)
    v_near = compute_target_vol(p2, eq_rel=0.045, counted_rel=0.045, r_norm=0.5, qual_days=2)
    assert v_dd < v_start
    assert v_near < compute_target_vol(p2, eq_rel=0.0, counted_rel=0.0, r_norm=0.5, qual_days=2)

    # Endgame BTC qualifying micro-trade triggers once target hit & qual_days < 4
    assert should_run_endgame_microtrade(p1, eq_rel=0.102, counted_rel=0.101, qual_days=2) is True
    assert should_run_endgame_microtrade(p1, eq_rel=0.102, counted_rel=0.101, qual_days=4) is False
    assert compute_target_vol(p1, eq_rel=0.102, counted_rel=0.101, r_norm=0.5, qual_days=2) == 0.0
    micro = build_endgame_btc_microtrade(10000.0, 100000.0)
    assert micro["inst_id"] == "BTC-USDT"
    assert micro["notional_usd"] == 550.0
    assert micro["tp_price"] == 101150.0
    assert micro["sl_price"] == 98850.0


def test_v3_funded_cppi_express_payout_leverage_and_gross_cap() -> None:
    pf = PRESETS["CFG_V3_FUNDED_2STEP_CPPI"]
    assert pf.gross_cap == 1.75
    assert leverage_for_coin("BTC", pf) == 15
    assert leverage_for_coin("ETH", pf) == 15
    assert leverage_for_coin("AAVE", pf) == 10

    # Grossman-Zhou CPPI contracts sharply in drawdown and expands mildly in profit
    v_0 = compute_target_vol(pf, eq_rel=0.0, counted_rel=0.0, r_norm=0.5, qual_days=0, first_payout_done=True)
    v_dn = compute_target_vol(pf, eq_rel=-0.05, counted_rel=-0.05, r_norm=0.5, qual_days=0, first_payout_done=True)
    v_up = compute_target_vol(pf, eq_rel=0.025, counted_rel=0.025, r_norm=0.5, qual_days=0, first_payout_done=True)
    assert v_dn < 0.60 * v_0
    assert v_up > v_0

    # Cycle 1 Express Deposit Recovery triggers at +0.50% when first_payout_done=False
    a_c1 = evaluate_m15_watchdog(
        pf, equity_usd=10055, initial_balance_usd=10000, day_start_equity_usd=10000, first_payout_done=False
    )
    assert a_c1.action == "FLATTEN_AND_REQUEST_PAYOUT"
    assert "CYCLE1_EXPRESS_DEPOSIT_RECOVERY" in a_c1.reason

    # Cycle 2+ does NOT trigger at +0.55%, waits for +4.85%
    a_c2_wait = evaluate_m15_watchdog(
        pf, equity_usd=10055, initial_balance_usd=10000, day_start_equity_usd=10000, first_payout_done=True
    )
    assert a_c2_wait.action == "OK"
    a_c2_pay = evaluate_m15_watchdog(
        pf, equity_usd=10488, initial_balance_usd=10000, day_start_equity_usd=10200, first_payout_done=True
    )
    assert a_c2_pay.action == "FLATTEN_AND_REQUEST_PAYOUT"

    # Funded Gross Auto-Deleverage triggers at >= 1.85x before HyroTrader 2.0x hard cap
    a_del = evaluate_m15_watchdog(
        pf,
        equity_usd=10020,
        initial_balance_usd=10000,
        day_start_equity_usd=10000,
        first_payout_done=True,
        current_gross_leverage=1.88,
    )
    assert a_del.action == "DELEVERAGE_FUNDED_GROSS"


def test_v3_veto_rouge_and_blofin_batch_oneway_trigger() -> None:
    # Quiet trend -> CLEAR
    t = np.arange(70, dtype=float)
    quiet_btc = 80000.0 * np.exp(0.004 * t)
    v_ok = evaluate_veto_rouge(quiet_btc)
    assert v_ok["veto"] is False

    # Acute 7d crash shock -> VETO (RV7/RV60 > 1.80)
    shock_btc = quiet_btc.copy()
    shock_btc[-7:] = shock_btc[-8] * np.array([0.92, 1.04, 0.85, 0.96, 0.82, 0.95, 0.80])
    v_shock = evaluate_veto_rouge(shock_btc)
    assert v_shock["veto"] is True
    assert "ACUTE_VOL_SHOCK" in v_shock["reason"]

    # BloFin v3 API payloads: One-way Mode, batch-orders post_only, amend-batch-orders, catastrophic trigger SL
    calls = []

    def mock_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        calls.append((method, url, json.loads(body.decode("utf-8")) if body else None))
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [{
                    "instId": "BTC-USDT", "state": "live", "contractValue": "0.001",
                    "minSize": "1", "lotSize": "1", "tickSize": "0.1", "maxLeverage": "100",
                }],
            }).encode("utf-8")
        if "books" in url:
            return json.dumps({"code": "0", "data": [{"bids": [["99999.5", "2"]], "asks": [["100000.5", "2"]]}]}).encode("utf-8")
        return json.dumps({"code": "0", "data": [{"orderId": "ord_1"}]}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=mock_transport)
    assert cli.ensure_one_way_mode() is True
    ob = cli.get_orderbook_top("BTC-USDT")
    assert ob["best_bid"] == 99999.5 and ob["best_ask"] == 100000.5

    p = cli.build_order_payload(inst_id="BTC-USDT", side="buy", contracts=5.0, order_type="post_only", price=99999.54)
    assert p["positionSide"] == "net"
    assert p["orderType"] == "post_only"
    assert p["price"] == "99999.5"
    cli.place_batch_orders([p])
    cli.amend_batch_orders([{"instId": "BTC-USDT", "orderId": "ord_1", "newPrice": "99999.6"}])
    cli.place_catastrophic_trigger_sl(inst_id="BTC-USDT", side="sell", contracts=5.0, trigger_price=88000.0)

    paths = [c[1] for c in calls]
    assert any("set-position-mode" in u for u in paths)
    assert any("batch-orders" in u for u in paths)
    assert any("amend-batch-orders" in u for u in paths)
    assert any("order-algo" in u for u in paths)


