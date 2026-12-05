"""Hyperliquid Isolated Sub-Account Adapter (ALO Maker Priority + Mandatory Native Exchange SL).

CRITICAL ISOLATION INVARIANT:
  - Must use a dedicated isolated sub-account address (distinct from A_Crypto3_H4 V3 main account).
  - Never submits an order without a valid native exchange stop-loss trigger price.
  - Defaults to SHADOW mode; LIVE requires double lock.
"""

from __future__ import annotations

import uuid
from typing import Optional

from alpha_event_committee.execution.base import (
    ExecutionMode,
    OrderReceipt,
    verify_live_double_lock,
)

BROKER_NAME = "HYPERLIQUID_ISOLATED_SUBACCOUNT"


class HyperliquidIsolatedAdapter:
    """Hyperliquid isolated sub-account executor (SHADOW / Testnet PAPER / Mainnet LIVE)."""

    def __init__(
        self,
        *,
        mode: ExecutionMode = ExecutionMode.SHADOW,
        subaccount_address: Optional[str] = None,
        forbidden_v3_main_address: Optional[str] = None,
        confirm_live: bool = False,
    ) -> None:
        if (
            subaccount_address
            and forbidden_v3_main_address
            and subaccount_address.lower() == forbidden_v3_main_address.lower()
        ):
            raise ValueError(
                "ISOLATION VIOLATION: subaccount_address matches frozen A_Crypto3_H4 V3 main account!"
            )
        self.mode = mode
        self.subaccount_address = subaccount_address
        self.confirm_live = confirm_live

    def place_isolated_order_with_native_sl(
        self,
        *,
        coin: str,
        side: str,
        notional_usd: float,
        limit_price: float,
        stop_loss_pct: float,
        watchdog_live_allowed: bool = True,
    ) -> OrderReceipt:
        if side not in {"LONG", "SHORT"}:
            raise ValueError(f"Invalid side: {side}")
        if limit_price <= 0 or notional_usd <= 0:
            raise ValueError("limit_price and notional_usd must be positive")
        if stop_loss_pct <= 0 or stop_loss_pct > 0.25:
            return OrderReceipt(
                broker=BROKER_NAME,
                mode=self.mode.value,
                symbol=coin,
                side=side,
                notional_usd=notional_usd,
                limit_price=limit_price,
                stop_loss_price=None,
                status="REJECTED",
                order_id="",
                note="MANDATORY_NATIVE_SL_INVALID",
            )

        if self.mode == ExecutionMode.LIVE:
            verify_live_double_lock(self.confirm_live, watchdog_live_allowed)
            if not self.subaccount_address:
                raise ValueError("subaccount_address is required for LIVE Hyperliquid execution")

        sl_price = (
            round(limit_price * (1.0 - stop_loss_pct), 6)
            if side == "LONG"
            else round(limit_price * (1.0 + stop_loss_pct), 6)
        )

        if self.mode == ExecutionMode.SHADOW:
            oid = f"SHADOW-HL-{uuid.uuid4().hex[:10]}"
            return OrderReceipt(
                broker=BROKER_NAME,
                mode=self.mode.value,
                symbol=coin,
                side=side,
                notional_usd=round(notional_usd, 4),
                limit_price=limit_price,
                stop_loss_price=sl_price,
                status="SIMULATED_SHADOW",
                order_id=oid,
                note=f"ALO_MAKER + NATIVE_SL@{sl_price}",
            )

        raise NotImplementedError(
            "Hyperliquid Testnet/Mainnet live signing is intentionally deferred until Phase 2/3 "
            "after Phase 1 Replay GO verdict (keeps zero signing keys in Phase 0-1)."
        )

