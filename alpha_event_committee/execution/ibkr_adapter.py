"""IBKR Ireland Cash Account Adapter (Long-Only, T+1 GFV Guard, IB Gateway Auto-Ready).

Supports:
  - SHADOW mode (default): zero broker connectivity required, records simulated limit orders
    and tracks T+1 settled cash in SQLite to validate GFV prevention during Phase 2.
  - PAPER / LIVE mode: lazy import of `ib_async` connecting to IB Gateway (port 4002 Paper / 4001 Live).
"""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from typing import Optional

from alpha_event_committee.execution.base import (
    ExecutionMode,
    OrderReceipt,
    verify_live_double_lock,
)
from alpha_event_committee.storage.db import CommitteeDB

BROKER_NAME = "IBKR_IRELAND_CASH"


def next_us_business_day(d: date) -> date:
    """Compute T+1 business day (skips Saturday/Sunday; US holidays can be plugged in)."""
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


class IBKRCashAdapter:
    """IBKR Cash Account execution engine with strict T+1 Good Faith Violation guard."""

    def __init__(
        self,
        db: CommitteeDB,
        *,
        mode: ExecutionMode = ExecutionMode.SHADOW,
        gateway_host: str = "127.0.0.1",
        gateway_port: int = 4002,  # 4002 = IB Gateway Paper, 4001 = IB Gateway Live
        client_id: int = 42,
        confirm_live: bool = False,
    ) -> None:
        self.db = db
        self.mode = mode
        self.gateway_host = gateway_host
        self.gateway_port = gateway_port
        self.client_id = client_id
        self.confirm_live = confirm_live

    def get_settled_cash(self, as_of_date: str) -> float:
        return self.db.get_cash_balances(BROKER_NAME, as_of_date)["settled_cash_usd"]

    def place_limit_buy(
        self,
        *,
        symbol: str,
        notional_usd: float,
        limit_price: float,
        trade_date: str,
        event_id: str,
        watchdog_live_allowed: bool = True,
        estimated_commission_usd: float = 0.35,
    ) -> OrderReceipt:
        if limit_price <= 0 or notional_usd <= 0:
            raise ValueError("limit_price and notional_usd must be positive")

        if self.mode == ExecutionMode.LIVE:
            verify_live_double_lock(self.confirm_live, watchdog_live_allowed)

        # Strict Cash Account T+1 GFV check
        required_cash = notional_usd + estimated_commission_usd
        settled = self.get_settled_cash(trade_date)
        if settled < required_cash:
            return OrderReceipt(
                broker=BROKER_NAME,
                mode=self.mode.value,
                symbol=symbol,
                side="LONG",
                notional_usd=notional_usd,
                limit_price=limit_price,
                stop_loss_price=None,
                status="REJECTED",
                order_id="",
                note=f"GFV_GUARD: settled_cash={settled:.2f} < required={required_cash:.2f}",
            )

        qty = int(notional_usd // limit_price)
        if qty < 1:
            return OrderReceipt(
                broker=BROKER_NAME,
                mode=self.mode.value,
                symbol=symbol,
                side="LONG",
                notional_usd=notional_usd,
                limit_price=limit_price,
                stop_loss_price=None,
                status="REJECTED",
                order_id="",
                note="WHOLE_SHARE_QTY_ZERO",
            )

        actual_notional = round(qty * limit_price, 4)
        td = date.fromisoformat(trade_date)
        settle_str = next_us_business_day(td).isoformat()

        if self.mode == ExecutionMode.SHADOW:
            oid = f"SHADOW-IBKR-{uuid.uuid4().hex[:10]}"
            self.db.add_cash_entry(
                broker=BROKER_NAME,
                tx_type="BUY",
                amount_usd=-(actual_notional + estimated_commission_usd),
                trade_date=trade_date,
                settle_date=settle_str,
                ref_event_id=event_id,
            )
            return OrderReceipt(
                broker=BROKER_NAME,
                mode=self.mode.value,
                symbol=symbol,
                side="LONG",
                notional_usd=actual_notional,
                limit_price=limit_price,
                stop_loss_price=None,
                status="SIMULATED_SHADOW",
                order_id=oid,
                note=f"qty={qty}, settle={settle_str}",
            )

        # PAPER / LIVE via IB Gateway (lazy import so Phase 0-2 needs zero pip deps)
        try:
            from ib_async import IB, LimitOrder, Stock  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ib_async is required for PAPER/LIVE IB Gateway mode. "
                "Install it in your VPS venv before enabling IBKR PAPER/LIVE."
            ) from exc

        ib = IB()
        ib.connect(self.gateway_host, self.gateway_port, clientId=self.client_id, timeout=15)
        try:
            contract = Stock(symbol, "SMART", "USD")
            ib.qualifyContracts(contract)
            order = LimitOrder("BUY", qty, round(limit_price, 4), tif="DAY")
            trade = ib.placeOrder(contract, order)
            ib.sleep(1.0)
            oid = str(trade.order.orderId)
        finally:
            ib.disconnect()

        self.db.add_cash_entry(
            broker=BROKER_NAME,
            tx_type="BUY",
            amount_usd=-(actual_notional + estimated_commission_usd),
            trade_date=trade_date,
            settle_date=settle_str,
            ref_event_id=event_id,
        )
        return OrderReceipt(
            broker=BROKER_NAME,
            mode=self.mode.value,
            symbol=symbol,
            side="LONG",
            notional_usd=actual_notional,
            limit_price=limit_price,
            stop_loss_price=None,
            status="SUBMITTED_PAPER" if self.mode == ExecutionMode.PAPER else "SUBMITTED_LIVE",
            order_id=oid,
            note=f"qty={qty}, settle={settle_str}",
        )

    def record_sell_proceeds(
        self,
        *,
        proceeds_usd: float,
        trade_date: str,
        event_id: str,
        commission_usd: float = 0.35,
    ) -> str:
        """Record sell proceeds that settle on T+1 business day (unavailable until settle_date)."""
        td = date.fromisoformat(trade_date)
        settle_str = next_us_business_day(td).isoformat()
        self.db.add_cash_entry(
            broker=BROKER_NAME,
            tx_type="SELL",
            amount_usd=round(proceeds_usd - commission_usd, 4),
            trade_date=trade_date,
            settle_date=settle_str,
            ref_event_id=event_id,
        )
        return settle_str

