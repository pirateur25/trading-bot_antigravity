#!/usr/bin/env python3
"""Real-Time BloFin Private WebSocket Watchdog (< 2s latency, HyroTrader v3).

Defense-in-depth Layer 2 (runs alongside Layer 1 H4 `post_only` + BloFin server trigger SL
and Layer 3 GitHub Actions M15 polling fallback):
  - Connects to `wss://demo-trading-openapi.blofin.com/ws/private` (or `mainnet`)
  - Authenticates via BloFin API v1 HMAC-SHA256 (`GET /users/self/verify`)
  - Subscribes to `account` and `positions` push channels + 20s heartbeat `"ping"`
  - Enforces sub-2s execution of:
      * Funded Cycle 1 Express Deposit Recovery (+0.50%) & Cycle 2+ Payout Trigger (+4.85% / +4.92%)
      * Funded Gross Auto-Deleverage (>= 1.85x -> trim back to 1.70x)
      * Max Static DD Emergency Guard (-D_max + 1.2%)
      * Daily Soft-Trim (-48% D_day) & Daily Hard-Stop Flatten (-68% D_day)
      * Eval Anti-Consistency Profit Cap (35% / 39% of target)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from hyro_acrypto3_bot.blofin_client import BloFinV1Client, InstrumentSpec
from hyro_acrypto3_bot.config import BLOFIN_WS_PRIVATE_ENDPOINTS, PRESETS, HyroPreset
from hyro_acrypto3_bot.prop_risk import WatchdogAction, evaluate_m15_watchdog, rollover_utc_day_state
from hyro_acrypto3_bot.run_bot import DEFAULT_STATE_PATH, load_state, save_state, send_telegram


def build_ws_login_payload(client: BloFinV1Client, *, ts_ms: Optional[str] = None, nonce: Optional[str] = None) -> Dict[str, Any]:
    """Build exact BloFin API v1 private WebSocket authentication message."""
    ts = ts_ms or str(int(time.time() * 1000))
    n = nonce or str(uuid.uuid4())
    sig = client.sign("/users/self/verify", "GET", ts, n, "")
    return {
        "op": "login",
        "args": [{
            "apiKey": client.api_key,
            "passphrase": client.passphrase,
            "timestamp": ts,
            "nonce": n,
            "sign": sig,
        }],
    }


def build_ws_subscribe_payload() -> Dict[str, Any]:
    """Subscribe to BloFin private account equity and live positions channels."""
    return {
        "op": "subscribe",
        "args": [
            {"channel": "account"},
            {"channel": "positions"},
        ],
    }


def parse_ws_account_equity(msg: Dict[str, Any]) -> Optional[float]:
    """Extract live USDT account equity from a BloFin `account` WebSocket push payload."""
    arg = msg.get("arg") or {}
    if arg.get("channel") != "account":
        return None
    data = msg.get("data")
    row = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
    if not isinstance(row, dict):
        return None
    eq = float(row.get("totalEquity") or 0.0)
    if eq > 0:
        return eq
    for d in row.get("details") or []:
        if isinstance(d, dict) and d.get("currency") == "USDT":
            val = float(d.get("equity") or d.get("balance") or 0.0)
            if val > 0:
                return val
    return None


def parse_ws_positions_gross(
    msg: Dict[str, Any],
    specs: Dict[str, InstrumentSpec],
    initial_balance_usd: float,
) -> Optional[float]:
    """Compute live cumulative gross leverage (Notional / E_0) from a BloFin `positions` push payload."""
    arg = msg.get("arg") or {}
    if arg.get("channel") != "positions":
        return None
    rows = msg.get("data")
    if not isinstance(rows, list) or initial_balance_usd <= 0:
        return None
    total_notional = 0.0
    for p in rows:
        if not isinstance(p, dict):
            continue
        sz = abs(float(p.get("positions") or 0.0))
        if sz <= 0:
            continue
        inst_id = str(p.get("instId") or "")
        spec = specs.get(inst_id)
        cval = spec.contract_val if spec else 1.0
        mark = float(p.get("markPrice") or p.get("averagePrice") or 0.0)
        total_notional += sz * cval * mark
    return round(total_notional / initial_balance_usd, 6)


class WSWatchdogEngine:
    """Deterministic sub-2s state & execution handler for incoming WebSocket ticks."""

    def __init__(
        self,
        *,
        client: BloFinV1Client,
        preset: HyroPreset,
        state_path: Path,
        initial_balance_usd: float,
        dry_run: bool = False,
        notify_telegram: bool = False,
        min_action_interval_s: float = 3.0,
    ) -> None:
        self.client = client
        self.preset = preset
        self.state_path = state_path
        self.initial_balance_usd = initial_balance_usd
        self.dry_run = dry_run
        self.notify_telegram = notify_telegram
        self.min_action_interval_s = min_action_interval_s
        self.last_equity = initial_balance_usd
        self.last_gross = 0.0
        self._last_action_mono = 0.0

    def _cancel_all_open_orders(self) -> None:
        try:
            pend = self.client.get_pending_orders()
            if pend:
                self.client.cancel_batch_orders(
                    [{"instId": p["instId"], "orderId": p["orderId"]} for p in pend if p.get("orderId")]
                )
        except Exception:
            pass
        try:
            algos = self.client.get_pending_algo_orders("trigger")
            if algos:
                self.client.cancel_algo_orders(
                    [{"instId": a["instId"], "algoId": a["algoId"]} for a in algos if a.get("algoId")]
                )
        except Exception:
            pass

    def handle_tick(
        self,
        *,
        equity_usd: Optional[float] = None,
        gross_leverage: Optional[float] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Evaluate live equity/gross tick and execute protective action immediately if breached."""
        if equity_usd is not None and equity_usd > 0:
            self.last_equity = float(equity_usd)
        if gross_leverage is not None and gross_leverage >= 0:
            self.last_gross = float(gross_leverage)

        now = now_utc or datetime.now(timezone.utc)
        state_existed = self.state_path.exists()
        state = load_state(self.state_path, self.initial_balance_usd, self.preset.name)
        state["preset"] = self.preset.name
        init_bal = float(state.get("initial_balance_usd", self.initial_balance_usd))

        prev_utc_day = state.get("current_utc_day")
        state = rollover_utc_day_state(
            state, current_equity=self.last_equity, initial_balance=init_bal, preset=self.preset, now_utc=now
        )
        # On brand-new state file, keep conservative initial_balance as day_start if already in drawdown
        if not state_existed and prev_utc_day is None:
            state["day_start_equity"] = round(max(init_bal, self.last_equity), 4)
        if (not state_existed) or (prev_utc_day != state.get("current_utc_day")):
            save_state(self.state_path, state)
        wd: WatchdogAction = evaluate_m15_watchdog(
            self.preset,
            equity_usd=self.last_equity,
            initial_balance_usd=init_bal,
            day_start_equity_usd=float(state["day_start_equity"]),
            soft_trimmed_today=bool(state["soft_trimmed_today"]),
            day_locked=bool(state["day_locked"]),
            payout_locked=bool(state["payout_locked"]),
            first_payout_done=bool(state.get("first_payout_done", False)),
            current_gross_leverage=self.last_gross,
        )

        event: Dict[str, Any] = {
            "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "equity_usd": round(self.last_equity, 2),
            "eq_rel_pct": round(wd.eq_rel * 100.0, 2),
            "day_pnl_pct": round(wd.day_pnl_rel * 100.0, 2),
            "gross_leverage": round(self.last_gross, 4),
            "action": wd.action,
            "reason": wd.reason,
            "executed": False,
        }

        if wd.action == "OK":
            return event

        # Debounce burst ticks after an execution
        now_mono = time.monotonic()
        if (now_mono - self._last_action_mono) < self.min_action_interval_s:
            event["debounced"] = True
            return event

        # Avoid repeatedly firing flattens once already locked & flat
        if wd.action in {"HARD_FLATTEN_LOCK_DAY", "HARD_FLATTEN_PROFIT_CAP", "FLATTEN_AND_REQUEST_PAYOUT"}:
            already_locked = bool(state.get("day_locked")) and (not wd.lock_until_manual_reset or bool(state.get("payout_locked")))
            if already_locked and self.last_gross <= 0.001:
                return event
            if not self.dry_run:
                self.client.ensure_one_way_mode()
                self._cancel_all_open_orders()
                event["orders"] = self.client.flatten_all_positions()
            state["day_locked"] = True
            if wd.lock_until_manual_reset:
                state["payout_locked"] = True
            self.last_gross = 0.0
            event["executed"] = True

        elif wd.action == "DELEVERAGE_FUNDED_GROSS":
            keep_frac = min(0.95, 1.70 / max(1e-6, self.last_gross))
            if not self.dry_run:
                self.client.ensure_one_way_mode()
                event["orders"] = self.client.trim_all_positions(keep_fraction=keep_frac)
            self.last_gross = round(self.last_gross * keep_frac, 4)
            event["executed"] = True

        elif wd.action == "SOFT_TRIM_50PCT":
            if not self.dry_run:
                self.client.ensure_one_way_mode()
                event["orders"] = self.client.trim_all_positions(keep_fraction=0.50)
            state["soft_trimmed_today"] = True
            self.last_gross = round(self.last_gross * 0.50, 4)
            event["executed"] = True

        if event["executed"]:
            self._last_action_mono = now_mono
            state["last_action"] = f"WS_{wd.action}"
            state["last_equity_usd"] = round(self.last_equity, 4)
            state["last_run_utc"] = event["utc"]
            save_state(self.state_path, state)
            if self.notify_telegram:
                send_telegram(
                    f"<b>[Hyro WS Watchdog &lt;2s — {wd.action}]</b>\n"
                    f"Preset: {self.preset.name}\n"
                    f"Equity: ${self.last_equity:,.2f} ({wd.eq_rel*100:+.2f}%) | Jour: {wd.day_pnl_rel*100:+.2f}%\n"
                    f"Gross: {self.last_gross:.2f}x | Raison: {wd.reason}"
                )
        return event


async def run_ws_watchdog_loop(
    engine: WSWatchdogEngine,
    *,
    env: str = "demo",
    heartbeat_s: float = 20.0,
    rest_sync_s: float = 30.0,
) -> None:
    """Persistent async WebSocket Watchdog with auto-reconnect, 20s heartbeat & REST fallback sync."""
    try:
        import aiohttp
    except ImportError as exc:
        raise RuntimeError("aiohttp is required for ws_watchdog.py (`pip install aiohttp`).") from exc

    ws_url = BLOFIN_WS_PRIVATE_ENDPOINTS.get(env, BLOFIN_WS_PRIVATE_ENDPOINTS["demo"])
    specs = engine.client.get_all_swap_instruments()
    backoff_s = 1.0

    async with aiohttp.ClientSession() as session:
        while True:
            try:
                # Initial REST snapshot before opening stream
                bal = engine.client.get_account_balance()
                pos_list = engine.client.get_positions()
                init_gross = sum(p.notional_usd for p in pos_list) / max(1e-6, engine.initial_balance_usd)
                ev0 = engine.handle_tick(equity_usd=bal.equity, gross_leverage=init_gross)
                print(json.dumps({"event": "REST_INIT_SYNC", **ev0}), flush=True)

                async with session.ws_connect(ws_url, heartbeat=None, receive_timeout=heartbeat_s + 15.0) as ws:
                    await ws.send_json(build_ws_login_payload(engine.client))
                    backoff_s = 1.0
                    logged_in = False
                    last_ping = time.monotonic()
                    last_rest = time.monotonic()

                    while True:
                        now_m = time.monotonic()
                        if now_m - last_ping >= heartbeat_s:
                            await ws.send_str("ping")
                            last_ping = now_m

                        if now_m - last_rest >= rest_sync_s:
                            try:
                                b_sync = engine.client.get_account_balance()
                                p_sync = engine.client.get_positions()
                                g_sync = sum(p.notional_usd for p in p_sync) / max(1e-6, engine.initial_balance_usd)
                                ev_s = engine.handle_tick(equity_usd=b_sync.equity, gross_leverage=g_sync)
                                if ev_s["action"] != "OK":
                                    print(json.dumps({"event": "REST_FALLBACK_ACTION", **ev_s}), flush=True)
                            except Exception:
                                pass
                            last_rest = now_m

                        try:
                            msg = await asyncio.wait_for(ws.receive(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue

                        if msg.type == aiohttp.WSMsgType.TEXT:
                            txt = msg.data.strip()
                            if txt.lower() == "pong":
                                continue
                            try:
                                payload = json.loads(txt)
                            except Exception:
                                continue

                            if payload.get("event") == "login":
                                if str(payload.get("code", "0")) == "0":
                                    logged_in = True
                                    await ws.send_json(build_ws_subscribe_payload())
                                    print(json.dumps({"event": "WS_LOGGED_IN_AND_SUBSCRIBED", "url": ws_url}), flush=True)
                                else:
                                    raise RuntimeError(f"BloFin WS login failed: {payload}")
                                continue

                            if not logged_in:
                                continue

                            eq_val = parse_ws_account_equity(payload)
                            gross_val = parse_ws_positions_gross(payload, specs, engine.initial_balance_usd)
                            if eq_val is not None or gross_val is not None:
                                ev = engine.handle_tick(equity_usd=eq_val, gross_leverage=gross_val)
                                if ev["action"] != "OK":
                                    print(json.dumps({"event": "WS_ACTION", **ev}), flush=True)

                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break

            except Exception as exc:
                print(json.dumps({"event": "WS_RECONNECT", "error": str(exc), "backoff_s": backoff_s}), flush=True)
                await asyncio.sleep(backoff_s)
                backoff_s = min(30.0, backoff_s * 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="HyroTrader Real-Time BloFin WebSocket Watchdog (<2s)")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="CFG_V3_2STEP_P1")
    parser.add_argument("--env", choices=["demo", "mainnet"], default="demo")
    parser.add_argument("--initial-balance", type=float, default=10000.0)
    parser.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--dry-run", action="store_true", help="Do not send flatten/trim orders to BloFin")
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    client = BloFinV1Client(
        api_key=os.environ.get("BLOFIN_API_KEY", ""),
        api_secret=os.environ.get("BLOFIN_API_SECRET", ""),
        passphrase=os.environ.get("BLOFIN_PASSPHRASE", ""),
        env=args.env,
    )
    engine = WSWatchdogEngine(
        client=client,
        preset=preset,
        state_path=Path(args.state_path),
        initial_balance_usd=args.initial_balance,
        dry_run=args.dry_run,
        notify_telegram=args.notify_telegram,
    )
    asyncio.run(run_ws_watchdog_loop(engine, env=args.env))


if __name__ == "__main__":
    main()
