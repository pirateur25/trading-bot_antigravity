#!/usr/bin/env python3
"""HyroTrader A_Crypto3_H4 Top-20 Runner v3 (BloFin Demo Free Trial / Mainnet / Dry-Run).

Two execution cycles:
  - `--cycle watchdog` (every 15m via cron-job.org, or sub-2s WebSocket daemon on VPS):
      Checks BloFin equity & gross leverage, enforces:
        * Funded Cycle 1 Express Deposit Recovery (+0.50%) -> Cycle 2+ Payout Trigger (+4.85% / +4.92%)
        * Funded Gross Auto-Deleverage (>= 1.85x -> trim back to 1.70x, buffer under 2.0x rule)
        * Max DD Emergency Guard (-D_max + 1.2%)
        * Daily Soft-Trim (-48% v3 / -55% v2 of D_day) & Hard-Stop Flatten (-68% v3 / -75% v2 of D_day)
        * Eval 40% Consistency Profit Cap (Soft 35% / Hard 39% v3 of target)
  - `--cycle h4` (every 4h at HH:04 UTC — 4 min after funding settlement):
      Runs Watchdog first, enforces BloFin One-way Mode (`net_mode`) + 15x/10x leverage,
      checks Veto Rouge Anti-Catastrophe on initial launch, handles Endgame BTC micro-trade
      if target is already hit, and executes Top-20 net rebalance via native `batch-orders` (`post_only`).
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hyro_acrypto3_bot.blofin_client import BloFinV1Client, OpenPosition
from hyro_acrypto3_bot.config import PRESETS, hl_coin_to_blofin_inst, leverage_for_coin
from hyro_acrypto3_bot.market_data import fetch_top20_market_panel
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
from hyro_acrypto3_bot.signal_engine import compute_acrypto3_unit_weights

DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "data" / "state_hyro_acrypto3.json"


def send_telegram(text: str) -> bool:
    token = os.environ.get("BOT_TOKEN", "").strip()
    chat_id = os.environ.get("CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text[:4000],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def load_state(path: Path, initial_balance: float, preset_name: str) -> Dict[str, Any]:
    if path.exists():
        st = json.loads(path.read_text(encoding="utf-8"))
        st.setdefault("first_payout_done", False)
        st.setdefault("challenge_started", False)
        st.setdefault("open_peak_notional_frac", {})
        st.setdefault("endgame_btc_opened_day", None)
        return st
    return {
        "preset": preset_name,
        "initial_balance_usd": initial_balance,
        "current_utc_day": None,
        "day_start_equity": initial_balance,
        "counted_profit_rel": 0.0,
        "qualifying_days": 0,
        "day_locked": False,
        "payout_locked": False,
        "first_payout_done": False,
        "challenge_started": False,
        "soft_trimmed_today": False,
        "had_qualifying_exposure_today": False,
        "open_peak_notional_frac": {},
        "endgame_btc_opened_day": None,
        "last_run_utc": None,
        "last_equity_usd": initial_balance,
        "last_action": "INIT",
    }


def save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def adjust_hl_price_for_blofin_inst(coin: str, inst_id: str, hl_px: float) -> float:
    """Convert Hyperliquid 1000x-prefixed quotes (kPEPE, kBONK, kSHIB...) to BloFin 1x quote scale when needed."""
    if hl_px <= 0:
        return hl_px
    is_hl_k_prefix = len(coin) >= 2 and coin[0] == "k" and coin[1].isupper()
    is_blofin_1000 = inst_id.upper().startswith("1000")
    if is_hl_k_prefix and not is_blofin_1000:
        return hl_px / 1000.0
    if not is_hl_k_prefix and is_blofin_1000:
        return hl_px * 1000.0
    return hl_px


def format_veto_telegram_line(veto_res: Dict[str, Any]) -> str:
    """Format clear Telegram status line for HyroTrader Veto Rouge / Feu Vert."""
    rv = float(veto_res.get("rv_ratio", 0.0))
    er = float(veto_res.get("er30", 0.0))
    fd = float(veto_res.get("funding_disp_ann", 0.0)) * 100.0
    if veto_res.get("veto"):
        return f"🔴 Veto Rouge: ACTIF — {veto_res.get('reason', 'BLOCKED')} (ER30={er:.2f} | Fund={fd:.1f}%)"
    return f"🟢 Feu Vert Hyro: CLEAR (RV7/60={rv:.2f}≤1.80 | ER30={er:.2f} | Fund={fd:.1f}%)"


def format_h4_telegram_message(
    *,
    preset: Any,
    env_label: str,
    execution_mode: str,
    equity: float,
    eq_rel: float,
    target_vol: float,
    gross_w: float,
    est_margin_pct: float,
    n_orders: int,
    r_comp: float,
    q_days: int,
    veto_res: Dict[str, Any],
) -> str:
    """Format the full H4 Telegram status message (tested against every HyroPreset)."""
    veto_line = format_veto_telegram_line(veto_res)
    qual_part = f" | Jours qualif: {q_days}/{preset.min_qual_days}" if preset.min_qual_days > 0 else ""
    return (
        f"<b>[Hyro A_Crypto3 V3.2 Carver H4 — {preset.name}]</b>\n"
        f"Env: {env_label} ({execution_mode}) | Equity: ${equity:,.2f} ({eq_rel*100:+.2f}%)\n"
        f"σ_target: {target_vol*100:.1f}% | Gross: {gross_w:.2f}x | Margin est.: {est_margin_pct:.1f}% E_0\n"
        f"Ordres batch: {n_orders} | Régime R: {r_comp:+.2f}{qual_part}\n"
        f"{veto_line}"
    )


def plan_rebalance_orders(
    *,
    client: BloFinV1Client,
    preset: Any,
    final_targets: Dict[str, float],
    cur_weights: Dict[str, float],
    pos_by_coin: Dict[str, OpenPosition],
    panel: Dict[str, Any],
    init_bal: float,
    execution_mode: str,
    endgame_active: bool,
    dry_run: bool,
    max_price_divergence: float = 0.25,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build BloFin orders with exact zombie full-close, BloFin-native pricing & price-divergence guard."""
    orders_plan: List[Dict[str, Any]] = []
    batch_meta: List[Dict[str, Any]] = []
    submitted_recs: List[Dict[str, Any]] = []

    for coin, tw in sorted(final_targets.items()):
        cw = cur_weights.get(coin, 0.0)
        pos = pos_by_coin.get(coin)
        is_full_close = bool(abs(tw) < 1e-6 and pos is not None and pos.contracts > 0)

        if is_full_close:
            # Always close zombie / delisted / dust positions using exact live BloFin contracts & instId
            assert pos is not None
            inst_id = pos.inst_id
            side = "sell" if pos.side_int == 1 else "buy"
            contracts = float(pos.contracts)
            is_reduce = True
            delta_usd = -pos.notional_usd * pos.side_int
            hl_px = float(panel.get("mark_prices", {}).get(coin, 0.0))
            exec_px = float(pos.mark_price or hl_px)
        else:
            delta_w = tw - cw
            if abs(delta_w) < 0.005:
                continue
            inst_id = panel.get("inst_map", {}).get(coin, hl_coin_to_blofin_inst(coin))
            delta_usd = delta_w * init_bal
            side = "buy" if delta_usd > 0 else "sell"
            is_reduce = bool(abs(tw) < abs(cw) and tw * cw >= 0)
            hl_px_raw = float(panel.get("mark_prices", {}).get(coin, 0.0))
            hl_px = adjust_hl_price_for_blofin_inst(coin, inst_id, hl_px_raw)
            exec_px = float(pos.mark_price) if (pos is not None and pos.mark_price > 0) else hl_px
            contracts = 0.0

        lev = leverage_for_coin(coin, preset)
        order_type = "market" if (execution_mode == "market" or endgame_active) else "post_only"

        # Fetch real BloFin orderbook price BEFORE sizing contracts so demo/feed divergences can never distort size
        ob_top: Optional[Dict[str, float]] = None
        if not dry_run:
            try:
                ob_top = client.get_orderbook_top(inst_id, size=5)
            except Exception:
                ob_top = None

        blofin_mid = float(ob_top["mid"]) if (ob_top and ob_top.get("mid", 0.0) > 0) else exec_px
        if not is_full_close:
            if not dry_run and not is_reduce and hl_px > 0 and blofin_mid > 0:
                div = abs(blofin_mid - hl_px) / hl_px
                if div > max_price_divergence:
                    orders_plan.append({
                        "coin": coin,
                        "inst_id": inst_id,
                        "side": side,
                        "order_type": order_type,
                        "leverage": lev,
                        "contracts": 0.0,
                        "price": str(round(blofin_mid, 6)),
                        "reduce_only": is_reduce,
                        "delta_usd": round(delta_usd, 2),
                        "target_w": round(tw, 4),
                        "status": "SKIPPED_PRICE_DIVERGENCE",
                        "divergence_pct": round(div * 100.0, 2),
                    })
                    continue
            contracts = client.compute_contracts(inst_id, delta_usd, blofin_mid) if blofin_mid > 0 else 0.0
            if contracts <= 0:
                continue

        limit_px: Optional[float] = None
        if order_type == "post_only":
            if ob_top and (ob_top.get("best_bid", 0.0) > 0 or ob_top.get("best_ask", 0.0) > 0):
                limit_px = ob_top["best_bid"] if side == "buy" else ob_top["best_ask"]
            else:
                limit_px = blofin_mid

        payload = client.build_order_payload(
            inst_id=inst_id,
            side=side,
            contracts=contracts,
            order_type=order_type,
            price=limit_px,
            reduce_only=is_reduce,
        )
        order_rec: Dict[str, Any] = {
            "coin": coin,
            "inst_id": inst_id,
            "side": side,
            "order_type": order_type,
            "leverage": lev,
            "contracts": contracts,
            "price": payload.get("price"),
            "reduce_only": is_reduce,
            "delta_usd": round(delta_usd, 2),
            "target_w": round(tw, 4),
            "status": "DRY_RUN",
        }
        if not dry_run:
            if not is_reduce:
                client.ensure_leverage(inst_id, leverage=lev)
            batch_meta.append({
                "inst_id": inst_id,
                "side": side,
                "reduce_only": is_reduce,
                "init_price": float(limit_px or blofin_mid),
                "contracts": contracts,
                "payload": payload,
            })
            submitted_recs.append(order_rec)
        orders_plan.append(order_rec)

    return orders_plan, batch_meta, submitted_recs


def sync_catastrophic_stop_losses(
    *,
    client: BloFinV1Client,
    preset: Any,
    live_pos: List[OpenPosition],
    inst_to_coin: Dict[str, str],
    daily_vols: Dict[str, float],
    init_bal: float,
    dry_run: bool,
    no_server_sl: bool,
    fallback_weights: Dict[str, float],
    fallback_marks: Dict[str, float],
) -> Dict[str, Any]:
    """Cancel old BloFin trigger algos cleanly (no stacking!) and sync liquidation-safe SLs from live BloFin marks."""
    if not dry_run:
        sl_weights: Dict[str, float] = {}
        sl_marks: Dict[str, float] = {}
        for pos in live_pos:
            coin = inst_to_coin.get(pos.inst_id, pos.inst_id.replace("-USDT", ""))
            sl_weights[coin] = (pos.notional_usd * pos.side_int) / max(1e-6, init_bal)
            sl_marks[coin] = float(pos.mark_price)
    else:
        sl_weights = dict(fallback_weights)
        sl_marks = dict(fallback_marks)

    sl_plan = compute_catastrophic_sl_plan(
        sl_weights,
        mark_prices=sl_marks,
        daily_vols=daily_vols,
        preset=preset,
    )

    cancelled_ok = 0
    cancel_errors = 0
    skipped_existing = 0
    placed_ok = 0
    placed_errors = 0

    if not dry_run and not no_server_sl:
        # 1. Cancel existing pending trigger algos one-by-one via POST /api/v1/trade/cancel-algo
        try:
            old_algos = client.get_pending_algo_orders("trigger")
            if old_algos:
                cancel_res = client.cancel_algo_orders(
                    [{"instId": a.get("instId", ""), "algoId": a["algoId"]} for a in old_algos if a.get("algoId")]
                )
                for cr in cancel_res:
                    if cr.get("ok"):
                        cancelled_ok += 1
                    else:
                        cancel_errors += 1
        except Exception:
            cancel_errors += 1

        # 2. Verify which instIds STILL hold a pending trigger algo so we NEVER stack duplicates
        still_pending_insts = set()
        try:
            rem_algos = client.get_pending_algo_orders("trigger")
            for a in rem_algos:
                if a.get("instId"):
                    still_pending_insts.add(str(a["instId"]))
        except Exception:
            pass

        sl_by_coin = {leg["coin"]: leg for leg in sl_plan["legs"]}
        for pos in live_pos:
            if pos.inst_id in still_pending_insts:
                skipped_existing += 1
                continue
            coin = inst_to_coin.get(pos.inst_id, pos.inst_id.replace("-USDT", ""))
            leg = sl_by_coin.get(coin)
            close_side = "sell" if pos.side_int == 1 else "buy"
            if leg is not None:
                trig = float(leg["trigger_price"])
            else:
                lev = max(1, leverage_for_coin(coin, preset))
                safe_dist = min(0.08, 0.65 / lev)
                trig = pos.mark_price * (1.0 - safe_dist if pos.side_int == 1 else 1.0 + safe_dist)
            try:
                client.place_catastrophic_trigger_sl(
                    inst_id=pos.inst_id,
                    side=close_side,
                    contracts=pos.contracts,
                    trigger_price=trig,
                )
                placed_ok += 1
            except Exception:
                placed_errors += 1

    return {
        "budget_dd_pct": sl_plan["budget_dd_pct"],
        "shock_k": sl_plan["shock_k"],
        "worst_simultaneous_loss_pct": sl_plan["worst_simultaneous_loss_pct"],
        "n_legs": len(sl_plan["legs"]),
        "cancelled_ok": cancelled_ok,
        "cancel_errors": cancel_errors,
        "skipped_existing": skipped_existing,
        "placed_live": placed_ok,
        "placed_errors": placed_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HyroTrader A_Crypto3_H4 Top-20 BloFin Bot v3")
    parser.add_argument("--cycle", choices=["h4", "watchdog"], required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="CFG_V3_2STEP_P1")
    parser.add_argument("--env", choices=["demo", "mainnet"], default="demo")
    parser.add_argument("--initial-balance", type=float, default=10000.0)
    parser.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--execution-mode", choices=["post_only", "market"], default="post_only")
    parser.add_argument("--chase-seconds", type=float, default=120.0, help="Max maker-chasing duration via amend-batch-orders")
    parser.add_argument("--no-server-sl", action="store_true", help="Disable server-side catastrophic trigger SL placement")
    parser.add_argument("--skip-veto-rouge", action="store_true", help="Bypass initial-launch Veto Rouge check")
    parser.add_argument("--dry-run", action="store_true", help="Compute live signals & orders without sending to BloFin")
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    state_path = Path(args.state_path)
    state = load_state(state_path, args.initial_balance, preset.name)
    state["preset"] = preset.name
    init_bal = float(state.get("initial_balance_usd", args.initial_balance))

    client = BloFinV1Client(
        api_key=os.environ.get("BLOFIN_API_KEY", ""),
        api_secret=os.environ.get("BLOFIN_API_SECRET", ""),
        passphrase=os.environ.get("BLOFIN_PASSPHRASE", ""),
        env=args.env,
    )

    if args.dry_run:
        equity = float(state.get("last_equity_usd", init_bal))
        positions = []
    else:
        try:
            bal = client.get_account_balance()
            equity = bal.equity if bal.equity > 0 else init_bal
            positions = client.get_positions()
        except Exception as exc:
            err_str = str(exc)
            err_low = err_str.lower()
            transient_markers = ("timed out", "timeout", "http 5", "rate-limit", "connection", "remote end closed", "temporary failure")
            if any(m in err_low for m in transient_markers):
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                skip_report = {
                    "utc": now_str,
                    "cycle": args.cycle,
                    "preset": preset.name,
                    "env": args.env,
                    "status": "TRANSIENT_API_TIMEOUT_SKIPPED",
                    "error": err_str[:300],
                }
                if args.notify_telegram:
                    send_telegram(
                        f"⚠️ <b>[Hyro A_Crypto3 {args.cycle.upper()} — {preset.name}]</b>\n"
                        f"BloFin API temporairement injoignable après 6 tentatives (cycle reporté au prochain cron) :\n"
                        f"<code>{err_str[:220]}</code>"
                    )
                print(json.dumps(skip_report, indent=2))
                return
            raise

    cur_gross = sum(p.notional_usd for p in positions) / max(1e-6, init_bal)

    now_utc = datetime.now(timezone.utc)
    state = rollover_utc_day_state(
        state, current_equity=equity, initial_balance=init_bal, preset=preset, now_utc=now_utc
    )

    # Track peak open notional per BloFin instId and credit a HyroTrader Trading Day ONLY upon close/flip (>= 5% E_0)
    qual_closes_detected: List[str] = []
    if not args.dry_run:
        inst_weights_pre = {
            p.inst_id: (p.notional_usd * p.side_int) / max(1e-6, init_bal) for p in positions
        }
        qual_closes_detected = update_qualifying_close_tracker(state, inst_weights_pre)

    # --- STEP 1: WATCHDOG ALWAYS RUNS FIRST (BOTH WATCHDOG AND H4 CYCLES) ---
    wd = evaluate_m15_watchdog(
        preset,
        equity_usd=equity,
        initial_balance_usd=init_bal,
        day_start_equity_usd=float(state["day_start_equity"]),
        soft_trimmed_today=bool(state["soft_trimmed_today"]),
        day_locked=bool(state["day_locked"]),
        payout_locked=bool(state["payout_locked"]),
        first_payout_done=bool(state.get("first_payout_done", False)),
        current_gross_leverage=cur_gross,
    )

    report: Dict[str, Any] = {
        "utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle": args.cycle,
        "preset": preset.name,
        "env": "dry_run" if args.dry_run else args.env,
        "execution_mode": args.execution_mode,
        "equity_usd": round(equity, 2),
        "eq_rel_pct": round(wd.eq_rel * 100.0, 2),
        "day_pnl_pct": round(wd.day_pnl_rel * 100.0, 2),
        "current_gross_leverage": round(cur_gross, 4),
        "watchdog_action": wd.action,
        "watchdog_reason": wd.reason,
        "orders": [],
    }

    if wd.action in {"HARD_FLATTEN_LOCK_DAY", "HARD_FLATTEN_PROFIT_CAP", "FLATTEN_AND_REQUEST_PAYOUT"}:
        if not args.dry_run:
            client.ensure_one_way_mode()
            # Cancel open maker & algo orders before emergency market flatten
            try:
                pend = client.get_pending_orders()
                if pend:
                    client.cancel_batch_orders([{"instId": p["instId"], "orderId": p["orderId"]} for p in pend if p.get("orderId")])
            except Exception:
                pass
            try:
                algos = client.get_pending_algo_orders("trigger")
                if algos:
                    client.cancel_algo_orders([{"instId": a["instId"], "algoId": a["algoId"]} for a in algos if a.get("algoId")])
            except Exception:
                pass
            if positions:
                report["orders"] = client.flatten_all_positions()
                update_qualifying_close_tracker(state, {})
        state["day_locked"] = True
        if wd.lock_until_manual_reset:
            state["payout_locked"] = True
        state["last_action"] = wd.action
        state["last_equity_usd"] = round(equity, 4)
        state["last_run_utc"] = report["utc"]
        save_state(state_path, state)
        if args.notify_telegram:
            send_telegram(
                f"<b>[Hyro A_Crypto3 v3 — {wd.action}]</b>\n"
                f"Preset: {preset.name} ({report['env']})\n"
                f"Equity: ${equity:,.2f} ({wd.eq_rel*100:+.2f}%) | Jour: {wd.day_pnl_rel*100:+.2f}%\n"
                f"Raison: {wd.reason}"
            )
        print(json.dumps(report, indent=2))
        return

    if wd.action == "DELEVERAGE_FUNDED_GROSS":
        keep_frac = min(0.95, 1.70 / max(1e-6, cur_gross))
        if not args.dry_run and positions:
            client.ensure_one_way_mode()
            report["orders"] = client.trim_all_positions(keep_fraction=keep_frac)
        state["last_action"] = wd.action
        state["last_equity_usd"] = round(equity, 4)
        state["last_run_utc"] = report["utc"]
        save_state(state_path, state)
        if args.notify_telegram:
            send_telegram(
                f"<b>[Hyro A_Crypto3 v3 — FUNDED AUTO-DELEVERAGE]</b>\n"
                f"Gross: {cur_gross:.2f}x -> 1.70x (keep {keep_frac*100:.0f}%)\n"
                f"Equity: ${equity:,.2f} ({wd.eq_rel*100:+.2f}%)"
            )
        print(json.dumps(report, indent=2))
        return

    if wd.action == "SOFT_TRIM_50PCT":
        if not args.dry_run and positions:
            client.ensure_one_way_mode()
            report["orders"] = client.trim_all_positions(keep_fraction=0.50)
        state["soft_trimmed_today"] = True
        state["last_action"] = wd.action
        state["last_equity_usd"] = round(equity, 4)
        state["last_run_utc"] = report["utc"]
        save_state(state_path, state)
        if args.notify_telegram:
            send_telegram(
                f"<b>[Hyro A_Crypto3 v3 — SOFT TRIM 50%]</b>\n"
                f"Equity: ${equity:,.2f} ({wd.eq_rel*100:+.2f}%) | Jour: {wd.day_pnl_rel*100:+.2f}%\n"
                f"Raison: {wd.reason}"
            )
        print(json.dumps(report, indent=2))
        return

    if args.cycle == "watchdog":
        # Safeguard: if an Endgame BTC qualifying micro-trade is still open near 23:30+ UTC, close it before midnight
        # so the closed trade settles on the current UTC day and officially counts as +1 HyroTrader Trading Day.
        if (
            not args.dry_run
            and state.get("endgame_btc_opened_day") == state.get("current_utc_day")
            and not state.get("had_qualifying_exposure_today", False)
            and now_utc.hour == 23
            and now_utc.minute >= 30
        ):
            btc_pos = next((p for p in positions if p.inst_id == "BTC-USDT" and p.contracts > 0), None)
            if btc_pos is not None:
                client.ensure_one_way_mode()
                opp_side = "sell" if btc_pos.side_int == 1 else "buy"
                try:
                    res_close = client.place_order(
                        inst_id="BTC-USDT",
                        side=opp_side,
                        contracts=btc_pos.contracts,
                        order_type="market",
                        reduce_only=True,
                    )
                    report["orders"] = [{"inst_id": "BTC-USDT", "side": opp_side, "contracts": btc_pos.contracts, "ok": True, "res": res_close}]
                    rem_weights = {
                        p.inst_id: (p.notional_usd * p.side_int) / max(1e-6, init_bal)
                        for p in positions
                        if p.inst_id != "BTC-USDT"
                    }
                    qual_closes_detected.extend(update_qualifying_close_tracker(state, rem_weights))
                except Exception as exc:
                    report["orders"] = [{"inst_id": "BTC-USDT", "ok": False, "error": str(exc)}]
        if qual_closes_detected:
            report["qualifying_closes"] = sorted(set(qual_closes_detected))
        state["last_action"] = "WATCHDOG_OK"
        state["last_equity_usd"] = round(equity, 4)
        state["last_run_utc"] = report["utc"]
        save_state(state_path, state)
        print(json.dumps(report, indent=2))
        return

    # --- STEP 2: H4 REBALANCE CYCLE (TOP-20 A_CRYPTO3) ---
    panel = fetch_top20_market_panel(client, top_k=preset.top_k)

    # Check Veto Rouge Anti-Catastrophe ONLY on initial fresh launch (never stalls an active challenge)
    btc_idx = panel["coins"].index("BTC") if "BTC" in panel["coins"] else 0
    veto_res = evaluate_veto_rouge(panel["d1_close"][:, btc_idx], panel["d1_funding"])
    report["veto_rouge"] = veto_res
    if (
        not args.skip_veto_rouge
        and preset.mode == "eval"
        and not state.get("challenge_started", False)
        and not positions
        and veto_res["veto"]
    ):
        state["last_action"] = "VETO_ROUGE_DEFER"
        state["last_equity_usd"] = round(equity, 4)
        state["last_run_utc"] = report["utc"]
        save_state(state_path, state)
        if args.notify_telegram:
            send_telegram(
                f"<b>[Hyro A_Crypto3 v3 — VETO ROUGE]</b>\n"
                f"Démarrage différé 48-72h: {veto_res['reason']}"
            )
        print(json.dumps(report, indent=2))
        return

    # Map current BloFin positions to weights on E_0 (fixed HyroTrader denominator)
    inst_to_coin = {v: k for k, v in panel["inst_map"].items()}
    cur_weights: Dict[str, float] = {}
    pos_by_coin: Dict[str, OpenPosition] = {}
    for pos in positions:
        coin = inst_to_coin.get(pos.inst_id, pos.inst_id.replace("-USDT", ""))
        cur_weights[coin] = (pos.notional_usd * pos.side_int) / init_bal
        pos_by_coin[coin] = pos

    # Check Endgame Qualifying Micro-Trade mode (target already hit, only qualifying days left)
    endgame_active = should_run_endgame_microtrade(
        preset,
        eq_rel=wd.eq_rel,
        counted_rel=float(state.get("counted_profit_rel", 0.0)),
        qual_days=int(state.get("qualifying_days", 0)),
    )
    if endgame_active:
        btc_px = panel["mark_prices"].get("BTC", 0.0)
        micro = build_endgame_btc_microtrade(init_bal, btc_px)
        final_targets = {c: 0.0 for c in cur_weights}
        today_str = state.get("current_utc_day")
        if state.get("had_qualifying_exposure_today", False):
            # Already logged a closed qualifying trade today -> stay flat until UTC rollover
            micro["phase"] = "WAIT_UTC_ROLLOVER"
        elif abs(cur_weights.get("BTC", 0.0)) >= 0.05:
            # Close the open 5.5% BTC micro-trade so it settles today & officially credits +1 Trading Day
            micro["phase"] = "CLOSE_TO_CREDIT_DAY"
        else:
            # Open 5.5% BTC micro-trade (will be closed on next H4 or 23:30 UTC watchdog)
            final_targets["BTC"] = micro["target_weight"]
            state["endgame_btc_opened_day"] = today_str
            micro["phase"] = "OPEN_QUALIFYING_MICROTRADE"
        report["endgame_microtrade"] = micro
        sig = {"port_vol_ann": 0.0, "lw_delta": 0.0, "regime": {"R_comp": 0.0, "r_norm": 0.5, "shock_mult": 1.0}}
        target_vol = 0.0
    else:
        sig = compute_acrypto3_unit_weights(
            panel["d1_close"], panel["h4_close"], panel["d1_funding"], panel["coins"]
        )
        regime = sig["regime"]
        target_vol = compute_target_vol(
            preset,
            eq_rel=wd.eq_rel,
            counted_rel=float(state.get("counted_profit_rel", 0.0)),
            r_norm=float(regime["r_norm"]),
            qual_days=int(state.get("qualifying_days", 0)),
            shock_mult=float(regime["shock_mult"]),
            first_payout_done=bool(state.get("first_payout_done", False)),
        )
        raw_targets = scale_and_cap_weights(
            sig["w_unit"],
            port_vol_ann=float(sig["port_vol_ann"]),
            target_vol_ann=target_vol,
            preset=preset,
        )
        final_targets = apply_rebalance_buffer(raw_targets, cur_weights, buffer_frac=preset.rebal_buffer)

    if not args.dry_run:
        client.ensure_one_way_mode()

    orders_plan, batch_meta, submitted_recs = plan_rebalance_orders(
        client=client,
        preset=preset,
        final_targets=final_targets,
        cur_weights=cur_weights,
        pos_by_coin=pos_by_coin,
        panel=panel,
        init_bal=init_bal,
        execution_mode=args.execution_mode,
        endgame_active=endgame_active,
        dry_run=args.dry_run,
    )

    chasing_summary: Dict[str, Any] = {}
    if not args.dry_run and batch_meta:
        try:
            if args.execution_mode == "post_only" and not endgame_active:
                chasing_summary = client.execute_post_only_with_chasing(
                    batch_meta,
                    chase_interval_s=15.0,
                    max_chase_s=max(0.0, float(args.chase_seconds)),
                    max_adverse_drift_bps=15.0,
                )
                batch_res = chasing_summary.get("batch_res", [])
            else:
                batch_res = client.place_batch_orders([m["payload"] for m in batch_meta])
            for idx_o, rec in enumerate(submitted_recs):
                rec["status"] = "SUBMITTED_BATCH"
                if isinstance(batch_res, list) and idx_o < len(batch_res):
                    rec["exchange_res"] = batch_res[idx_o]
            state["challenge_started"] = True
        except Exception as exc:
            for rec in submitted_recs:
                rec["status"] = "BATCH_ERROR"
                rec["error"] = str(exc)

    # Refresh actual post-execution BloFin positions for qualifying-close tracking & BloFin-native SL sync
    live_pos: List[OpenPosition] = []
    if not args.dry_run:
        try:
            live_pos = client.get_positions()
            live_inst_weights = {
                p.inst_id: (p.notional_usd * p.side_int) / max(1e-6, init_bal) for p in live_pos
            }
            qual_closes_detected.extend(update_qualifying_close_tracker(state, live_inst_weights))
        except Exception:
            live_pos = list(positions)

    # --- STEP 3: CALIBRATE & SYNC SERVER-SIDE CATASTROPHIC TRIGGER STOP-LOSSES (BloFin order-algo) ---
    d1_cl = panel["d1_close"]
    daily_vols: Dict[str, float] = {}
    for idx_c, c in enumerate(panel["coins"]):
        col = d1_cl[:, idx_c]
        valid = col[(col > 0) & (col == col)]
        if len(valid) >= 21:
            rets = (valid[1:] / valid[:-1]) - 1.0
            daily_vols[c] = float(rets[-20:].std(ddof=1))
        else:
            daily_vols[c] = 0.04

    sl_summary = sync_catastrophic_stop_losses(
        client=client,
        preset=preset,
        live_pos=live_pos,
        inst_to_coin=inst_to_coin,
        daily_vols=daily_vols,
        init_bal=init_bal,
        dry_run=args.dry_run,
        no_server_sl=args.no_server_sl,
        fallback_weights=final_targets,
        fallback_marks=panel["mark_prices"],
    )

    gross_w = round(sum(abs(v) for v in final_targets.values()), 4)
    net_w = round(sum(final_targets.values()), 4)
    est_margin_pct = round(
        sum(abs(v) / leverage_for_coin(c, preset) for c, v in final_targets.items()) * 100.0, 2
    )
    report.update({
        "n_universe_coins": len(panel["coins"]),
        "regime": sig["regime"],
        "target_vol_ann": target_vol,
        "port_vol_ann": sig["port_vol_ann"],
        "lw_delta": sig["lw_delta"],
        "gross_leverage": gross_w,
        "est_margin_pct_e0": est_margin_pct,
        "net_exposure": net_w,
        "active_legs": sum(1 for v in final_targets.values() if abs(v) > 0),
        "live_positions_after": len(live_pos) if not args.dry_run else None,
        "qualifying_closes": sorted(set(qual_closes_detected)) if qual_closes_detected else [],
        "orders": orders_plan,
        "chasing_summary": {k: v for k, v in chasing_summary.items() if k != "batch_res"} if chasing_summary else None,
        "catastrophic_sl_plan": sl_summary,
    })

    state["last_action"] = "ENDGAME_MICROTRADE" if endgame_active else "H4_REBALANCE"
    state["last_equity_usd"] = round(equity, 4)
    state["last_run_utc"] = report["utc"]
    save_state(state_path, state)

    if args.notify_telegram:
        send_telegram(
            format_h4_telegram_message(
                preset=preset,
                env_label=report["env"],
                execution_mode=args.execution_mode,
                equity=equity,
                eq_rel=wd.eq_rel,
                target_vol=target_vol,
                gross_w=gross_w,
                est_margin_pct=est_margin_pct,
                n_orders=len(orders_plan),
                r_comp=float(sig["regime"]["R_comp"]),
                q_days=int(state.get("qualifying_days", 0)),
                veto_res=veto_res,
            )
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
