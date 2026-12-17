"""Unit tests for HyroTrader A_Crypto3_H4 Top-20 presets, risk caps, M15 Watchdog & BloFin client."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pytest

from hyro_acrypto3_bot.blofin_client import BloFinV1Client, InstrumentSpec, OpenPosition, round_step
from hyro_acrypto3_bot.config import PRESETS, hl_coin_to_blofin_inst, leg_cap_for_coin, leverage_for_coin
from hyro_acrypto3_bot.prop_risk import (
    apply_rebalance_buffer,
    build_endgame_btc_microtrade,
    compute_catastrophic_sl_plan,
    compute_target_vol,
    evaluate_m15_watchdog,
    evaluate_veto_rouge,
    rollover_utc_day_state,
    scale_and_cap_weights,
    should_run_endgame_microtrade,
    update_qualifying_close_tracker,
)
from hyro_acrypto3_bot.run_bot import plan_rebalance_orders, sync_catastrophic_stop_losses
from hyro_acrypto3_bot.signal_engine import compute_acrypto3_unit_weights
from hyro_acrypto3_bot.ws_watchdog import (
    WSWatchdogEngine,
    build_ws_login_payload,
    build_ws_subscribe_payload,
    parse_ws_account_equity,
    parse_ws_positions_gross,
)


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
    assert leverage_for_coin("BTC", pf) == 8
    assert leverage_for_coin("ETH", pf) == 8
    assert leverage_for_coin("AAVE", pf) == 5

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
    cli.place_batch_orders([p, dict(p)])
    cli.amend_batch_orders([{"instId": "BTC-USDT", "orderId": "ord_1", "newPrice": "99999.6"}])
    cli.place_catastrophic_trigger_sl(inst_id="BTC-USDT", side="sell", contracts=5.0, trigger_price=88000.0)

    paths = [c[1] for c in calls]
    assert any("set-position-mode" in u for u in paths)
    assert any("batch-orders" in u for u in paths)
    assert any("amend-batch-orders" in u for u in paths)
    assert any("order-algo" in u for u in paths)


def test_catastrophic_server_sl_budget_and_maker_chasing() -> None:
    pf = PRESETS["CFG_V3_FUNDED_2STEP_CPPI"]  # D_day = 5% -> 78% budget = 3.90%
    weights = {"BTC": 0.25, "ETH": 0.25, "SOL": -0.20, "AAVE": -0.15, "LINK": 0.15}
    marks = {"BTC": 90000.0, "ETH": 3000.0, "SOL": 180.0, "AAVE": 200.0, "LINK": 18.0}
    vols = {"BTC": 0.03, "ETH": 0.04, "SOL": 0.06, "AAVE": 0.05, "LINK": 0.05}

    plan = compute_catastrophic_sl_plan(weights, mark_prices=marks, daily_vols=vols, preset=pf)
    assert plan["budget_dd_pct"] == 3.9
    assert plan["worst_simultaneous_loss_pct"] <= 3.95
    assert len(plan["legs"]) == 5
    btc_leg = next(x for x in plan["legs"] if x["coin"] == "BTC")
    sol_leg = next(x for x in plan["legs"] if x["coin"] == "SOL")
    assert btc_leg["side"] == "sell" and btc_leg["trigger_price"] < marks["BTC"]
    assert sol_leg["side"] == "buy" and sol_leg["trigger_price"] > marks["SOL"]

    # Test execute_post_only_with_chasing: round 1 amends, timeout cancels risk-increasing & market-fallbacks reduce_only
    called_urls = []
    pending_calls = {"n": 0}

    def chase_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        called_urls.append(url)
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [
                    {"instId": "BTC-USDT", "state": "live", "contractValue": "0.001", "minSize": "1", "lotSize": "1", "tickSize": "0.1", "maxLeverage": "100"},
                    {"instId": "ETH-USDT", "state": "live", "contractValue": "0.01", "minSize": "1", "lotSize": "1", "tickSize": "0.1", "maxLeverage": "100"},
                ],
            }).encode("utf-8")
        if url.endswith("/api/v1/trade/order"):
            payload = json.loads(body.decode("utf-8")) if body else {}
            oid = "o_inc" if payload.get("instId") == "BTC-USDT" else "o_red"
            return json.dumps({"code": "0", "data": [{"orderId": oid}]}).encode("utf-8")
        if "batch-orders" in url and "amend" not in url and "cancel" not in url:
            return json.dumps({"code": "0", "data": [{"orderId": "o_inc"}, {"orderId": "o_red"}]}).encode("utf-8")
        if "orders-pending" in url:
            pending_calls["n"] += 1
            return json.dumps({
                "code": "0",
                "data": [
                    {"orderId": "o_inc", "instId": "BTC-USDT", "price": "90000.0", "size": "5", "filledSize": "0"},
                    {"orderId": "o_red", "instId": "ETH-USDT", "price": "3000.0", "size": "10", "filledSize": "0"},
                ],
            }).encode("utf-8")
        if "books" in url:
            if "BTC" in url:
                return json.dumps({"code": "0", "data": [{"bids": [["90200.0", "2"]], "asks": [["90201.0", "2"]]}]}).encode("utf-8")
            return json.dumps({"code": "0", "data": [{"bids": [["2995.0", "2"]], "asks": [["2996.0", "2"]]}]}).encode("utf-8")
        return json.dumps({"code": "0", "data": [{"ok": True}]}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=chase_transport)
    p1 = cli.build_order_payload(inst_id="BTC-USDT", side="buy", contracts=5.0, order_type="post_only", price=90000.0, reduce_only=False)
    p2 = cli.build_order_payload(inst_id="ETH-USDT", side="sell", contracts=10.0, order_type="post_only", price=3000.0, reduce_only=True)
    summary = cli.execute_post_only_with_chasing(
        [
            {"inst_id": "BTC-USDT", "side": "buy", "reduce_only": False, "init_price": 90000.0, "contracts": 5.0, "payload": p1},
            {"inst_id": "ETH-USDT", "side": "sell", "reduce_only": True, "init_price": 3000.0, "contracts": 10.0, "payload": p2},
        ],
        chase_interval_s=0.01,
        max_chase_s=0.02,
    )
    assert summary["submitted"] == 2
    assert summary["amended_rounds"] >= 1
    assert summary["cancelled"] == 2
    assert summary["market_fallbacks"] == 1
    assert any("amend-batch-orders" in u for u in called_urls)
    assert any("cancel-order" in u for u in called_urls)
    assert any(u.endswith("/api/v1/trade/order") for u in called_urls)


def test_ws_watchdog_engine_realtime_triggers(tmp_path) -> None:
    calls = []

    def ws_rest_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        calls.append((method, url))
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [{"instId": "BTC-USDT", "state": "live", "contractValue": "0.001", "minSize": "1", "lotSize": "1", "tickSize": "0.1", "maxLeverage": "100"}],
            }).encode("utf-8")
        if "account/positions" in url:
            return json.dumps({
                "code": "0",
                "data": [{"instId": "BTC-USDT", "positions": "50", "averagePrice": "90000", "markPrice": "88000", "unrealizedPnl": "-100"}],
            }).encode("utf-8")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("api_k", "api_s", "pass", env="demo", transport=ws_rest_transport)

    # Login & subscribe payload formatting
    login_msg = build_ws_login_payload(cli, ts_ms="1700000000000", nonce="n1")
    assert login_msg["op"] == "login" and login_msg["args"][0]["apiKey"] == "api_k"
    sub_msg = build_ws_subscribe_payload()
    assert len(sub_msg["args"]) == 2

    # Parsing account equity & live gross leverage from WS push messages
    eq = parse_ws_account_equity({"arg": {"channel": "account"}, "data": [{"totalEquity": "9650.5"}]})
    assert eq == pytest.approx(9650.5)
    specs = {"BTC-USDT": InstrumentSpec("BTC-USDT", 0.001, 1.0, 1.0, 0.1, 100.0)}
    gross = parse_ws_positions_gross(
        {"arg": {"channel": "positions"}, "data": [{"instId": "BTC-USDT", "positions": "210", "markPrice": "90000"}]},
        specs,
        10000.0,
    )
    # 210 * 0.001 * 90000 = $18,900 -> 1.89x E_0
    assert gross == pytest.approx(1.89)

    # Engine executes HARD_FLATTEN_LOCK_DAY immediately when daily loss <= -68% D_day (-3.40%)
    st_file = tmp_path / "ws_state.json"
    eng = WSWatchdogEngine(
        client=cli,
        preset=PRESETS["CFG_V3_2STEP_P1"],
        state_path=st_file,
        initial_balance_usd=10000.0,
        dry_run=False,
        min_action_interval_s=0.0,
    )
    t_now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    ev_ok = eng.handle_tick(equity_usd=9950.0, gross_leverage=0.80, now_utc=t_now)
    assert ev_ok["action"] == "OK" and ev_ok["executed"] is False

    ev_soft = eng.handle_tick(equity_usd=9750.0, gross_leverage=0.80, now_utc=t_now)
    assert ev_soft["action"] == "SOFT_TRIM_50PCT" and ev_soft["executed"] is True

    ev_hard = eng.handle_tick(equity_usd=9650.0, gross_leverage=0.40, now_utc=t_now)
    assert ev_hard["action"] == "HARD_FLATTEN_LOCK_DAY" and ev_hard["executed"] is True
    assert any(u.endswith("/api/v1/trade/order") for _, u in calls)

    # Funded Cycle 1 Express Payout trigger (+0.50%)
    st_f = tmp_path / "ws_funded_state.json"
    eng_f = WSWatchdogEngine(
        client=cli,
        preset=PRESETS["CFG_V3_FUNDED_2STEP_CPPI"],
        state_path=st_f,
        initial_balance_usd=10000.0,
        dry_run=True,
        min_action_interval_s=0.0,
    )
    ev_pay = eng_f.handle_tick(equity_usd=10055.0, gross_leverage=0.50, now_utc=t_now)
    assert ev_pay["action"] == "FLATTEN_AND_REQUEST_PAYOUT" and ev_pay["executed"] is True


def test_blofin_fresh_nonce_on_retry_usdt_equity_and_partial_batch() -> None:
    nonces = []
    attempts = {"n": 0}

    def retry_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        nonces.append(headers.get("ACCESS-NONCE"))
        if "account/balance" in url:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionError("transient glitch")
            return json.dumps({
                "code": "0",
                "data": {
                    "totalEquity": "9992.53",
                    "details": [{"currency": "USDT", "equity": "10000.00", "balance": "10000.00", "available": "10000.00"}],
                },
            }).encode("utf-8")
        if "batch-orders" in url:
            # BloFin returns top-level code="1" on partial batch failure while data[] holds per-order statuses
            return json.dumps({
                "code": "1",
                "msg": "Partial failure",
                "data": [
                    {"orderId": "ok_1", "code": "0", "msg": ""},
                    {"orderId": "", "code": "150004", "msg": "Insufficient margin"},
                ],
            }).encode("utf-8")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=retry_transport)
    bal = cli.get_account_balance()
    assert bal.equity == pytest.approx(10000.0)
    assert len(nonces) == 2 and nonces[0] != nonces[1]

    res = cli.place_batch_orders([{"instId": "BTC-USDT"}, {"instId": "BTC-USDT"}])
    assert len(res) == 2 and res[0]["orderId"] == "ok_1" and res[1]["code"] == "150004"


def test_blofin_get_retries_six_times_and_order_post_no_timeout_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import hyro_acrypto3_bot.blofin_client as bc

    monkeypatch.setattr(bc.time, "sleep", lambda _s: None)
    calls = {"get": 0, "post_order": 0}

    def flaky_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        assert timeout == 30
        if method == "GET" and "account/balance" in url:
            calls["get"] += 1
            if calls["get"] < 5:
                raise TimeoutError("The read operation timed out")
            return json.dumps({
                "code": "0",
                "data": {"totalEquity": "9900", "details": [{"currency": "USDT", "equity": "9900.0"}]},
            }).encode("utf-8")
        if method == "POST" and url.endswith("/api/v1/trade/order"):
            calls["post_order"] += 1
            raise TimeoutError("The read operation timed out")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=flaky_transport)
    bal = cli.get_account_balance()
    assert bal.equity == pytest.approx(9900.0)
    assert calls["get"] == 5  # Surmonte 4 timeouts consécutifs sur GET

    with pytest.raises(RuntimeError, match="timed out"):
        cli.place_order(inst_id="BTC-USDT", side="buy", contracts=1.0, order_type="market")
    assert calls["post_order"] == 1  # Jamais de retry aveugle sur POST order après read timeout !


def test_bug1_isolated_leverage_liquidation_safe_sl_and_margin_cap() -> None:
    p1 = PRESETS["CFG_V3_2STEP_P1"]
    assert leverage_for_coin("BTC", p1) == 8
    assert leverage_for_coin("MON", p1) == 5

    # Even with extreme 12% daily vol & tiny weights (k_shock=3.5), SL MUST stay strictly below isolated liquidation!
    plan = compute_catastrophic_sl_plan(
        {"BTC": -0.04, "MON": -0.04, "ENA": -0.04},
        mark_prices={"BTC": 47000.0, "MON": 0.007, "ENA": 0.10},
        daily_vols={"BTC": 0.12, "MON": 0.12, "ENA": 0.12},
        preset=p1,
    )
    for leg in plan["legs"]:
        lev = leg["leverage"]
        approx_liq_pct = (1.0 / lev - 0.005) * 100.0  # ~12.0% at 8x, ~19.5% at 5x
        assert leg["sl_dist_pct"] <= (0.65 / lev) * 100.0 + 0.05
        assert leg["sl_dist_pct"] < approx_liq_pct - 3.5

    # Margin cap <= 22% E_0 (under HyroTrader 25% funded rule) holds even at aggressive target vol
    pf = PRESETS["CFG_V3_FUNDED_2STEP_CPPI"]
    w_unit = {c: 0.20 for c in ["BTC", "ETH", "SOL", "XRP", "BNB", "LTC", "LINK", "ADA", "AVAX", "AAVE"]}
    w_capped = scale_and_cap_weights(w_unit, port_vol_ann=0.10, target_vol_ann=0.80, preset=pf)
    est_margin = sum(abs(v) / leverage_for_coin(c, pf) for c, v in w_capped.items())
    assert est_margin <= pf.max_margin_frac + 1e-4


def test_bug2_zombie_and_dust_positions_always_closed() -> None:
    p1 = PRESETS["CFG_V3_2STEP_P1"]

    def mock_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [
                    {"instId": "MON-USDT", "state": "live", "contractValue": "1", "minSize": "1", "lotSize": "1", "tickSize": "0.00001", "maxLeverage": "50"},
                    {"instId": "SUI-USDT", "state": "live", "contractValue": "1", "minSize": "1", "lotSize": "1", "tickSize": "0.0001", "maxLeverage": "50"},
                ],
            }).encode("utf-8")
        if "books" in url and "MON-USDT" in url:
            return json.dumps({"code": "0", "data": [{"bids": [["0.00678", "100"]], "asks": [["0.00680", "100"]]}]}).encode("utf-8")
        if "books" in url and "SUI-USDT" in url:
            return json.dumps({"code": "0", "data": [{"bids": [["0.5790", "100"]], "asks": [["0.5795", "100"]]}]}).encode("utf-8")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=mock_transport)
    # MON dropped out of Top-20 (NOT in panel["mark_prices"]!), SUI is $0.58 dust (< 0.005 weight)
    pos_mon = OpenPosition("MON-USDT", "short", -1, 174520.0, 174520.0, 0.00749, 0.00679, 1184.99, 120.46)
    pos_sui = OpenPosition("SUI-USDT", "short", -1, 1.0, 1.0, 0.5913, 0.5793, 0.58, 0.01)
    orders_plan, batch_meta, submitted_recs = plan_rebalance_orders(
        client=cli,
        preset=p1,
        final_targets={"MON": 0.0, "SUI": 0.0},
        cur_weights={"MON": -0.1185, "SUI": -0.000058},
        pos_by_coin={"MON": pos_mon, "SUI": pos_sui},
        panel={"inst_map": {"BTC": "BTC-USDT"}, "mark_prices": {"BTC": 47000.0}},  # Neither MON nor SUI in Top-20!
        init_bal=10000.0,
        execution_mode="post_only",
        endgame_active=False,
        dry_run=False,
    )
    by_inst = {o["inst_id"]: o for o in orders_plan}
    assert "MON-USDT" in by_inst and by_inst["MON-USDT"]["contracts"] == 174520.0
    assert by_inst["MON-USDT"]["side"] == "buy" and by_inst["MON-USDT"]["reduce_only"] is True
    assert "SUI-USDT" in by_inst and by_inst["SUI-USDT"]["contracts"] == 1.0
    assert by_inst["SUI-USDT"]["side"] == "buy" and by_inst["SUI-USDT"]["reduce_only"] is True
    assert len(batch_meta) == 2 and len(submitted_recs) == 2


def test_bug3_blofin_native_sizing_price_divergence_and_whitelist_cap() -> None:
    p1 = PRESETS["CFG_V3_2STEP_P1"]
    # Whitelist cap: only majors (25%) and established large-caps (10%) exceed 4.5% E_0
    assert leg_cap_for_coin("BTC", p1) == 0.25
    assert leg_cap_for_coin("LINK", p1) == 0.10
    assert leg_cap_for_coin("MON", p1) == 0.045
    assert leg_cap_for_coin("FET", p1) == 0.045
    assert leg_cap_for_coin("XPL", p1) == 0.045
    assert leg_cap_for_coin("DOGE", p1) == 0.045

    w_capped = scale_and_cap_weights(
        {"BTC": 0.30, "LINK": 0.25, "MON": -0.35, "FET": -0.30, "XPL": -0.25},
        port_vol_ann=0.20,
        target_vol_ann=0.40,
        preset=p1,
    )
    assert abs(w_capped.get("MON", 0.0)) <= 0.045 + 1e-6
    assert abs(w_capped.get("FET", 0.0)) <= 0.045 + 1e-6
    assert abs(w_capped.get("XPL", 0.0)) <= 0.045 + 1e-6
    assert abs(w_capped.get("LINK", 0.0)) <= 0.10 + 1e-6

    # BloFin-native pricing + 25% divergence guard
    def mock_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [
                    {"instId": "MON-USDT", "state": "live", "contractValue": "1", "minSize": "1", "lotSize": "1", "tickSize": "0.00001", "maxLeverage": "50"},
                    {"instId": "ETH-USDT", "state": "live", "contractValue": "0.01", "minSize": "1", "lotSize": "1", "tickSize": "0.01", "maxLeverage": "100"},
                ],
            }).encode("utf-8")
        if "books" in url and "MON-USDT" in url:
            # BloFin Demo price is 6x higher than HL (0.0075 vs 0.00125) -> MUST SKIP!
            return json.dumps({"code": "0", "data": [{"bids": [["0.00749", "100"]], "asks": [["0.00751", "100"]]}]}).encode("utf-8")
        if "books" in url and "ETH-USDT" in url:
            # BloFin ETH is $2,000 while HL ETH is $1,800 (+11.1% < 25%) -> sized with BloFin $2,000, NOT $1,800!
            return json.dumps({"code": "0", "data": [{"bids": [["1999.0", "10"]], "asks": [["2001.0", "10"]]}]}).encode("utf-8")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=mock_transport)
    orders_plan, batch_meta, submitted_recs = plan_rebalance_orders(
        client=cli,
        preset=p1,
        final_targets={"MON": -0.04, "ETH": 0.10},
        cur_weights={},
        pos_by_coin={},
        panel={"inst_map": {"MON": "MON-USDT", "ETH": "ETH-USDT"}, "mark_prices": {"MON": 0.00125, "ETH": 1800.0}},
        init_bal=10000.0,
        execution_mode="post_only",
        endgame_active=False,
        dry_run=False,
    )
    by_coin = {o["coin"]: o for o in orders_plan}
    assert by_coin["MON"]["status"] == "SKIPPED_PRICE_DIVERGENCE"
    assert len(batch_meta) == 1 and len(submitted_recs) == 1
    # $1,000 at BloFin $2,000 = 0.50 ETH = 50 contracts (NOT 55 contracts from HL $1,800!)
    assert by_coin["ETH"]["contracts"] == 50.0


def test_bug4_cancel_algo_singular_endpoint_and_no_sl_stacking(monkeypatch: pytest.MonkeyPatch) -> None:
    import hyro_acrypto3_bot.blofin_client as bc

    monkeypatch.setattr(bc.time, "sleep", lambda _s: None)
    calls = []
    pending_calls = {"n": 0}

    def mock_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        parsed_body = json.loads(body.decode("utf-8")) if body else None
        calls.append((method, url, parsed_body))
        if "instruments" in url:
            return json.dumps({
                "code": "0",
                "data": [
                    {"instId": "BTC-USDT", "state": "live", "contractValue": "0.001", "minSize": "1", "lotSize": "1", "tickSize": "0.1", "maxLeverage": "100"},
                    {"instId": "UNI-USDT", "state": "live", "contractValue": "1", "minSize": "1", "lotSize": "1", "tickSize": "0.001", "maxLeverage": "50"},
                ],
            }).encode("utf-8")
        if "orders-algo-pending" in url:
            pending_calls["n"] += 1
            if pending_calls["n"] == 1:
                return json.dumps({
                    "code": "0",
                    "data": [
                        {"instId": "BTC-USDT", "algoId": "a_btc_old"},
                        {"instId": "UNI-USDT", "algoId": "a_uni_stuck"},
                    ],
                }).encode("utf-8")
            # After cancel attempt, BTC is gone but UNI is still pending (simulated cancel glitch)
            return json.dumps({"code": "0", "data": [{"instId": "UNI-USDT", "algoId": "a_uni_stuck"}]}).encode("utf-8")
        if url.endswith("/api/v1/trade/cancel-algo"):
            assert isinstance(parsed_body, dict) and "algoId" in parsed_body
            if parsed_body["algoId"] == "a_uni_stuck":
                return json.dumps({"code": "152001", "msg": "busy"}).encode("utf-8")
            return json.dumps({"code": "0", "data": {"algoId": parsed_body["algoId"]}}).encode("utf-8")
        if url.endswith("/api/v1/trade/order-algo"):
            return json.dumps({"code": "0", "data": {"algoId": "a_new"}}).encode("utf-8")
        return json.dumps({"code": "0", "data": []}).encode("utf-8")

    cli = BloFinV1Client("k", "s", "p", env="demo", transport=mock_transport)
    live_pos = [
        OpenPosition("BTC-USDT", "short", -1, 10.0, 0.01, 47000.0, 48000.0, 480.0, -10.0),
        OpenPosition("UNI-USDT", "short", -1, 15.0, 15.0, 4.0, 4.0, 60.0, 0.0),
    ]
    summary = sync_catastrophic_stop_losses(
        client=cli,
        preset=PRESETS["CFG_V3_2STEP_P1"],
        live_pos=live_pos,
        inst_to_coin={"BTC-USDT": "BTC", "UNI-USDT": "UNI"},
        daily_vols={"BTC": 0.04, "UNI": 0.08},
        init_bal=10000.0,
        dry_run=False,
        no_server_sl=False,
        fallback_weights={},
        fallback_marks={"BTC": 99999.0},  # Intentionally wrong HL price to verify BloFin mark (48000) is used!
    )
    assert not any("cancel-algos" in u for _, u, _ in calls)  # NEVER plural /cancel-algos!
    cancel_calls = [b for _, u, b in calls if u.endswith("/api/v1/trade/cancel-algo")]
    assert len(cancel_calls) == 2
    assert summary["cancelled_ok"] == 1 and summary["cancel_errors"] == 1
    assert summary["skipped_existing"] == 1  # UNI NOT stacked!
    assert summary["placed_live"] == 1       # Only BTC placed fresh!

    # Verify BTC SL was anchored to BloFin markPrice=48000 (NOT HL 99999!) and inside 8x liq safety cap (<= 8.125%)
    placed_payloads = [b for _, u, b in calls if u.endswith("/api/v1/trade/order-algo")]
    assert len(placed_payloads) == 1 and placed_payloads[0]["instId"] == "BTC-USDT"
    trig_px = float(placed_payloads[0]["triggerPrice"])
    assert 48000.0 < trig_px <= 48000.0 * (1.0 + 0.65 / 8.0 + 0.001)


def test_bug5_qualifying_days_only_on_close_replays_free_trial() -> None:
    p1 = PRESETS["CFG_V3_2STEP_P1"]
    state = {
        "current_utc_day": "2026-12-06",
        "day_start_equity": 10000.0,
        "counted_profit_rel": 0.0,
        "qualifying_days": 0,
        "day_locked": False,
        "soft_trimmed_today": False,
        "had_qualifying_exposure_today": False,
        "open_peak_notional_frac": {},
    }
    # Dec 6-8: BTC 5.7% held OPEN -> MUST NOT credit any trading day yet
    assert update_qualifying_close_tracker(state, {"BTC-USDT": -0.057, "ADA-USDT": 0.01}) == []
    for d in (7, 8, 9):
        state = rollover_utc_day_state(
            state, current_equity=9950.0, initial_balance=10000.0, preset=p1,
            now_utc=datetime(2026, 12, d, 0, 5, tzinfo=timezone.utc),
        )
    assert state["qualifying_days"] == 0

    # Dec 9: BTC 5.7% closes -> credits Day 1 on rollover to Dec 10!
    assert update_qualifying_close_tracker(state, {"ADA-USDT": 0.01}) == ["BTC-USDT"]
    state = rollover_utc_day_state(
        state, current_equity=9900.0, initial_balance=10000.0, preset=p1,
        now_utc=datetime(2026, 12, 10, 0, 5, tzinfo=timezone.utc),
    )
    assert state["qualifying_days"] == 1

    # Dec 10: small 2% trade opens & closes -> NOT >= 5% -> stays at 1
    assert update_qualifying_close_tracker(state, {"SOL-USDT": -0.02}) == []
    assert update_qualifying_close_tracker(state, {}) == []
    state = rollover_utc_day_state(
        state, current_equity=9920.0, initial_balance=10000.0, preset=p1,
        now_utc=datetime(2026, 12, 11, 0, 5, tzinfo=timezone.utc),
    )
    assert state["qualifying_days"] == 1

    # Dec 11: ETH 7.9% opens & closes -> Day 2 on rollover to Dec 12!
    assert update_qualifying_close_tracker(state, {"ETH-USDT": -0.079, "XPL-USDT": -0.078}) == []
    assert update_qualifying_close_tracker(state, {"XPL-USDT": -0.078}) == ["ETH-USDT"]
    state = rollover_utc_day_state(
        state, current_equity=9960.0, initial_balance=10000.0, preset=p1,
        now_utc=datetime(2026, 12, 12, 0, 5, tzinfo=timezone.utc),
    )
    assert state["qualifying_days"] == 2

    # Dec 12: XPL 7.8% closes -> Day 3 on rollover to Dec 13!
    assert update_qualifying_close_tracker(state, {"MON-USDT": -0.044}) == ["XPL-USDT"]
    state = rollover_utc_day_state(
        state, current_equity=9900.0, initial_balance=10000.0, preset=p1,
        now_utc=datetime(2026, 12, 13, 0, 5, tzinfo=timezone.utc),
    )
    assert state["qualifying_days"] == 3

    # Sign flip on a >= 5% position also counts as a close!
    assert update_qualifying_close_tracker(state, {"BTC-USDT": 0.055}) == []
    assert update_qualifying_close_tracker(state, {"BTC-USDT": -0.055}) == ["BTC-USDT"]
    assert state["had_qualifying_exposure_today"] is True


def test_v32_carver_no_lone_coin_p3_inflation_and_true_regime_gates() -> None:
    """V3.2 Carver must NEVER inflate a lone active P3 coin AND must preserve g_p2 / g_p3 scaling."""
    from hyro_acrypto3_bot.signal_engine import compute_acrypto3_unit_weights, compute_p3_h4_fast

    rng = np.random.default_rng(7)
    n_coins = 20
    coins = ["BTC", "ETH", "SOL", "BNB", "XRP"] + [f"ALT{i}" for i in range(15)]

    # Bear market: 19 coins trending down with calm vol (vf <= vs -> P3=0), ONLY 1 memecoin trending up!
    d1_close = np.zeros((90, n_coins), dtype=float)
    h4_close = np.zeros((420, n_coins), dtype=float)
    for j in range(n_coins):
        if j == 19:
            # Lone uptrending memecoin
            d_rets = 0.008 + rng.normal(0.0, 0.025, size=90)
            h_rets = 0.002 + rng.normal(0.0, 0.012, size=420)
        else:
            # Steady grind down with lower recent vol so conditional short (vf > vs) stays inactive
            d_rets = -0.005 + rng.normal(0.0, 0.02, size=90)
            h_noise = np.concatenate([rng.normal(0.0, 0.025, size=360), rng.normal(0.0, 0.008, size=60)])
            h_rets = -0.001 + h_noise
        d1_close[:, j] = 100.0 * np.cumprod(1.0 + d_rets)
        h4_close[:, j] = 100.0 * np.cumprod(1.0 + h_rets)

    d1_fund = rng.normal(0.0001, 0.0002, size=(90, n_coins))
    w3 = compute_p3_h4_fast(h4_close, d1_fund)
    # Lone memecoin must get a Carver fractional bet (~0.01 / sqrt(20) / sigma_d), NOT inflated to 100% gross!
    assert w3[19] > 0.0
    assert abs(w3[19]) < 0.12

    res = compute_acrypto3_unit_weights(d1_close, h4_close, d1_fund, coins)
    # P3 gross must stay much smaller than a full-universe 1%/d pillar (no lone-coin inflation!)
    assert res["pillar_gross"]["P3"] < 0.15
    # Regime gate g_p2 must be active (< 1.0 in bear) and genuinely reflected in w_unit
    assert 0.30 <= res["regime"]["g_p2"] <= 1.0
    assert res["port_vol_ann"] >= 0.05


def test_k_prefix_1000x_price_adjustment_and_veto_telegram_line() -> None:
    """kPEPE (HL 1000x) vs PEPE-USDT (BloFin 1x) must NOT false-trigger divergence guard; real 40% gap still skips."""
    from hyro_acrypto3_bot.run_bot import (
        adjust_hl_price_for_blofin_inst,
        format_h4_telegram_message,
        format_veto_telegram_line,
        plan_rebalance_orders,
    )

    assert abs(adjust_hl_price_for_blofin_inst("kPEPE", "PEPE-USDT", 0.0040) - 0.0000040) < 1e-12
    assert abs(adjust_hl_price_for_blofin_inst("kPEPE", "1000PEPE-USDT", 0.0040) - 0.0040) < 1e-12
    assert abs(adjust_hl_price_for_blofin_inst("BTC", "BTC-USDT", 50000.0) - 50000.0) < 1e-9

    class _FakeKPepeClient:
        def get_orderbook_top(self, inst_id: str, size: int = 5):
            if inst_id == "PEPE-USDT":
                return {"mid": 0.00000402, "best_bid": 0.00000401, "best_ask": 0.00000403}
            return {"mid": 1.40, "best_bid": 1.39, "best_ask": 1.41}  # 40% off vs HL 1.00

        def compute_contracts(self, inst_id: str, usd: float, px: float) -> float:
            return round(abs(usd) / max(1e-12, px * 10000.0), 1)

        def build_order_payload(self, **kw):
            return {"instId": kw["inst_id"], "side": kw["side"], "price": str(kw["price"]), "size": str(kw["contracts"])}

        def ensure_leverage(self, inst_id: str, leverage: int):
            return None

    orders_plan, batch_meta, _ = plan_rebalance_orders(
        client=_FakeKPepeClient(),  # type: ignore[arg-type]
        preset=PRESETS["CFG_V3_2STEP_P1"],
        final_targets={"kPEPE": 0.02, "MON": 0.02},
        cur_weights={},
        pos_by_coin={},
        panel={
            "mark_prices": {"kPEPE": 0.0040, "MON": 1.00},
            "inst_map": {"kPEPE": "PEPE-USDT", "MON": "MON-USDT"},
        },
        init_bal=10000.0,
        execution_mode="post_only",
        endgame_active=False,
        dry_run=False,
    )
    by_coin = {o["coin"]: o for o in orders_plan}
    # kPEPE passes cleanly (0.5% diff after 1000x adjustment)!
    assert by_coin["kPEPE"]["status"] != "SKIPPED_PRICE_DIVERGENCE"
    assert len(batch_meta) == 1 and batch_meta[0]["inst_id"] == "PEPE-USDT"
    # MON still blocked by real 40% divergence!
    assert by_coin["MON"]["status"] == "SKIPPED_PRICE_DIVERGENCE"

    line_ok = format_veto_telegram_line({"veto": False, "reason": "CLEAR_TO_LAUNCH", "rv_ratio": 1.29, "er30": 0.47, "funding_disp_ann": 0.208})
    line_red = format_veto_telegram_line({"veto": True, "reason": "ACUTE_VOL_SHOCK (RV7/RV60=1.99 > 1.80)", "rv_ratio": 1.99, "er30": 0.74, "funding_disp_ann": 0.252})
    assert "🟢 Feu Vert Hyro: CLEAR" in line_ok and "1.29" in line_ok
    assert "🔴 Veto Rouge: ACTIF" in line_red and "ACUTE_VOL_SHOCK" in line_red

    # Verify full Telegram message formats cleanly for EVERY HyroPreset (eval & funded)
    for pr in PRESETS.values():
        msg = format_h4_telegram_message(
            preset=pr,
            env_label="demo",
            execution_mode="post_only",
            equity=9980.0,
            eq_rel=-0.002,
            target_vol=0.142,
            gross_w=0.30,
            est_margin_pct=5.5,
            n_orders=4,
            r_comp=-0.86,
            q_days=2,
            veto_res={"veto": False, "reason": "CLEAR_TO_LAUNCH", "rv_ratio": 1.29, "er30": 0.47, "funding_disp_ann": 0.208},
        )
        assert "V3.2 Carver" in msg and "🟢 Feu Vert Hyro: CLEAR" in msg
        if pr.min_qual_days > 0:
            assert f"Jours qualif: 2/{pr.min_qual_days}" in msg





