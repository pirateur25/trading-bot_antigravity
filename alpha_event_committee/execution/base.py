"""Execution safety primitives and double-locked LIVE guard."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional

LIVE_UNLOCK_ENV = "ALPHA_COMMITTEE_LIVE_UNLOCK"
LIVE_UNLOCK_VALUE = "YES_I_CONFIRM_LIVE"


class ExecutionMode(str, Enum):
    SHADOW = "SHADOW"
    PAPER = "PAPER"
    LIVE = "LIVE"


class LiveExecutionLockedError(PermissionError):
    """Raised whenever LIVE mode is requested without satisfying the double lock."""


def verify_live_double_lock(confirm_live: bool, watchdog_live_allowed: bool) -> None:
    if not confirm_live:
        raise LiveExecutionLockedError("LIVE execution denied: confirm_live flag is False.")
    if os.environ.get(LIVE_UNLOCK_ENV, "").strip() != LIVE_UNLOCK_VALUE:
        raise LiveExecutionLockedError(
            f"LIVE execution denied: env {LIVE_UNLOCK_ENV} != {LIVE_UNLOCK_VALUE}."
        )
    if not watchdog_live_allowed:
        raise LiveExecutionLockedError("LIVE execution denied: Watchdog forbids live execution.")


@dataclass(frozen=True)
class OrderReceipt:
    broker: str
    mode: str
    symbol: str
    side: str
    notional_usd: float
    limit_price: float
    stop_loss_price: Optional[float]
    status: str  # SIMULATED_SHADOW | SUBMITTED_PAPER | SUBMITTED_LIVE | REJECTED
    order_id: str
    note: str = ""

