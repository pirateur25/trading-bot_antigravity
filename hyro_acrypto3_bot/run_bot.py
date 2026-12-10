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
from typing import Any, Dict, List

from hyro_acrypto3_bot.blofin_client import BloFinV1Client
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
        "last_run_utc": None,
        "last_equity_usd": initial_balance,
        "last_action": "INIT",
    }


def save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    for pos in positions:
        coin = inst_to_coin.get(pos.inst_id, pos.inst_id.replace("-USDT", ""))
        cur_weights[coin] = (pos.notional_usd * pos.side_int) / init_bal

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
        final_targets["BTC"] = micro["target_weight"]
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

    if any(abs(w) >= 0.05 for w in final_targets.values()):
        state["had_qualifying_exposure_today"] = True

    if not args.dry_run:
        client.ensure_one_way_mode()

    orders_plan: List[Dict[str, Any]] = []
    batch_meta: List[Dict[str, Any]] = []
    for coin, tw in sorted(final_targets.items()):
        cw = cur_weights.get(coin, 0.0)
        delta_w = tw - cw
        if abs(delta_w) < 0.005:
            continue
        inst_id = panel["inst_map"].get(coin, hl_coin_to_blofin_inst(coin))
        mark_px = panel["mark_prices"].get(coin, 0.0)
        delta_usd = delta_w * init_bal
        side = "buy" if delta_usd > 0 else "sell"
        contracts = client.compute_contracts(inst_id, delta_usd, mark_px) if mark_px > 0 else 0.0
        if contracts <= 0:
            continue

        lev = leverage_for_coin(coin, preset)
        is_reduce = bool(abs(tw) < abs(cw) and tw * cw >= 0)
        order_type = "market" if (args.execution_mode == "market" or endgame_active) else "post_only"
        limit_px = None
        if order_type == "post_only":
            if not args.dry_run:
                try:
                    ob = client.get_orderbook_top(inst_id, size=5)
                    limit_px = ob["best_bid"] if side == "buy" else ob["best_ask"]
                except Exception:
                    limit_px = mark_px
            else:
                limit_px = mark_px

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
        if not args.dry_run:
            client.ensure_leverage(inst_id, leverage=lev)
            batch_meta.append({
                "inst_id": inst_id,
                "side": side,
                "reduce_only": is_reduce,
                "init_price": float(limit_px or mark_px),
                "contracts": contracts,
                "payload": payload,
            })
        orders_plan.append(order_rec)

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
            for idx_o, rec in enumerate(orders_plan):
                rec["status"] = "SUBMITTED_BATCH"
                if isinstance(batch_res, list) and idx_o < len(batch_res):
                    rec["exchange_res"] = batch_res[idx_o]
            state["challenge_started"] = True
        except Exception as exc:
            for rec in orders_plan:
                rec["status"] = "BATCH_ERROR"
                rec["error"] = str(exc)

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

    sl_plan = compute_catastrophic_sl_plan(
        final_targets,
        mark_prices=panel["mark_prices"],
        daily_vols=daily_vols,
        preset=preset,
    )
    sl_placed: List[Dict[str, Any]] = []
    if not args.dry_run and not args.no_server_sl:
        # Cancel stale trigger algos and place fresh ones on actual live positions
        try:
            old_algos = client.get_pending_algo_orders("trigger")
            if old_algos:
                client.cancel_algo_orders([{"instId": a["instId"], "algoId": a["algoId"]} for a in old_algos if a.get("algoId")])
        except Exception:
            pass
        try:
            live_pos = client.get_positions()
            sl_by_inst = {
                panel["inst_map"].get(leg["coin"], hl_coin_to_blofin_inst(leg["coin"])): leg
                for leg in sl_plan["legs"]
            }
            for pos in live_pos:
                leg = sl_by_inst.get(pos.inst_id)
                if leg is None:
                    # Fallback 10% catastrophic SL for any residual position
                    trig = pos.mark_price * (0.90 if pos.side_int == 1 else 1.10)
                    close_side = "sell" if pos.side_int == 1 else "buy"
                else:
                    trig = leg["trigger_price"]
                    close_side = "sell" if pos.side_int == 1 else "buy"
                try:
                    res_sl = client.place_catastrophic_trigger_sl(
                        inst_id=pos.inst_id,
                        side=close_side,
                        contracts=pos.contracts,
                        trigger_price=trig,
                    )
                    sl_placed.append({"inst_id": pos.inst_id, "trigger_price": trig, "ok": True, "res": res_sl})
                except Exception as exc:
                    sl_placed.append({"inst_id": pos.inst_id, "trigger_price": trig, "ok": False, "error": str(exc)})
        except Exception:
            pass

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
        "orders": orders_plan,
        "chasing_summary": {k: v for k, v in chasing_summary.items() if k != "batch_res"} if chasing_summary else None,
        "catastrophic_sl_plan": {
            "budget_dd_pct": sl_plan["budget_dd_pct"],
            "shock_k": sl_plan["shock_k"],
            "worst_simultaneous_loss_pct": sl_plan["worst_simultaneous_loss_pct"],
            "n_legs": len(sl_plan["legs"]),
            "placed_live": len(sl_placed),
        },
    })

    state["last_action"] = "ENDGAME_MICROTRADE" if endgame_active else "H4_REBALANCE"
    state["last_equity_usd"] = round(equity, 4)
    state["last_run_utc"] = report["utc"]
    save_state(state_path, state)

    if args.notify_telegram:
        send_telegram(
            f"<b>[Hyro A_Crypto3 v3 H4 — {preset.name}]</b>\n"
            f"Env: {report['env']} ({args.execution_mode}) | Equity: ${equity:,.2f} ({wd.eq_rel*100:+.2f}%)\n"
            f"σ_target: {target_vol*100:.1f}% | Gross: {gross_w:.2f}x | Margin est.: {est_margin_pct:.1f}% E_0\n"
            f"Ordres batch: {len(orders_plan)} | Régime R: {sig['regime']['R_comp']:+.2f}"
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
