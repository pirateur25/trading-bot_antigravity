"""Independent Non-LLM Equity Watchdog & Circuit Breakers (FARSIGHT R2/R3).

Monitors mark-to-market equity strictly outside LLM inference:
  - Daily DD <= -3.0%: FREEZE_24H (blocks new entries for 24h)
  - Weekly DD <= -6.0%: SHADOW_MODE (suspends live execution -> shadow only)
  - Cumulative DD <= -12.0%: KILL_SWITCH_GLOBAL (flatten derivatives + manual unlock only)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from alpha_event_committee.storage.db import CommitteeDB

MANUAL_UNLOCK_TOKEN = "MANUAL_UNLOCK_CONFIRMED"


@dataclass(frozen=True)
class WatchdogSnapshot:
    status: str  # OK | FREEZE_24H | SHADOW_MODE | KILL_SWITCH_GLOBAL
    equity_usd: float
    peak_equity_usd: float
    daily_dd_pct: float
    weekly_dd_pct: float
    cumulative_dd_pct: float
    allow_new_entry: bool
    allow_live_execution: bool
    should_close_derivatives: bool
    freeze_until_utc: Optional[str]


class EquityWatchdog:
    """Stateful deterministic circuit-breaker backed by SQLite WAL."""

    def __init__(
        self,
        db: CommitteeDB,
        *,
        daily_dd_freeze_pct: float = -0.03,
        weekly_dd_shadow_pct: float = -0.06,
        cumulative_dd_killswitch_pct: float = -0.12,
        freeze_hours: int = 24,
    ) -> None:
        self.db = db
        self.daily_dd_freeze_pct = daily_dd_freeze_pct
        self.weekly_dd_shadow_pct = weekly_dd_shadow_pct
        self.cumulative_dd_killswitch_pct = cumulative_dd_killswitch_pct
        self.freeze_hours = freeze_hours

    def update(self, equity_usd: float, now_utc: Optional[datetime] = None) -> WatchdogSnapshot:
        if equity_usd < 0:
            raise ValueError("Equity cannot be negative")
        now = now_utc or datetime.now(timezone.utc)
        today_str = now.strftime("%Y-%m-%d")
        iso_year, iso_week, _ = now.isocalendar()
        week_str = f"{iso_year}-W{iso_week:02d}"

        prev = self.db.load_watchdog_state()
        if prev is None:
            peak_eq = equity_usd
            daily_hwm = equity_usd
            weekly_hwm = equity_usd
            prev_status = "OK"
            freeze_until = None
        else:
            peak_eq = max(float(prev["peak_equity_usd"]), equity_usd)
            daily_hwm = equity_usd if prev["daily_date"] != today_str else max(float(prev["daily_hwm_usd"]), equity_usd)
            weekly_hwm = equity_usd if prev["weekly_iso"] != week_str else max(float(prev["weekly_hwm_usd"]), equity_usd)
            prev_status = str(prev["status"])
            freeze_until = prev.get("freeze_until_utc")

        daily_dd = (equity_usd / daily_hwm - 1.0) if daily_hwm > 0 else 0.0
        weekly_dd = (equity_usd / weekly_hwm - 1.0) if weekly_hwm > 0 else 0.0
        cum_dd = (equity_usd / peak_eq - 1.0) if peak_eq > 0 else 0.0

        # Sticky KILL_SWITCH_GLOBAL until explicit manual reset
        if prev_status == "KILL_SWITCH_GLOBAL" or cum_dd <= self.cumulative_dd_killswitch_pct:
            status = "KILL_SWITCH_GLOBAL"
            freeze_until = None
        elif weekly_dd <= self.weekly_dd_shadow_pct:
            status = "SHADOW_MODE"
            freeze_until = None
        elif daily_dd <= self.daily_dd_freeze_pct:
            status = "FREEZE_24H"
            freeze_until = (now + timedelta(hours=self.freeze_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            # Check if an existing 24h freeze is still active
            if prev_status == "FREEZE_24H" and freeze_until:
                until_dt = datetime.strptime(freeze_until, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                if now < until_dt:
                    status = "FREEZE_24H"
                else:
                    status = "OK"
                    freeze_until = None
            elif prev_status == "SHADOW_MODE" and prev and prev["weekly_iso"] == week_str:
                status = "SHADOW_MODE"
            else:
                status = "OK"
                freeze_until = None

        self.db.save_watchdog_state({
            "peak_equity_usd": peak_eq,
            "daily_hwm_usd": daily_hwm,
            "daily_date": today_str,
            "weekly_hwm_usd": weekly_hwm,
            "weekly_iso": week_str,
            "status": status,
            "freeze_until_utc": freeze_until,
        })

        return WatchdogSnapshot(
            status=status,
            equity_usd=round(equity_usd, 4),
            peak_equity_usd=round(peak_eq, 4),
            daily_dd_pct=round(daily_dd, 6),
            weekly_dd_pct=round(weekly_dd, 6),
            cumulative_dd_pct=round(cum_dd, 6),
            allow_new_entry=(status == "OK"),
            allow_live_execution=(status == "OK"),
            should_close_derivatives=(status == "KILL_SWITCH_GLOBAL"),
            freeze_until_utc=freeze_until,
        )

    def manual_reset(self, current_equity_usd: float, confirm_token: str, now_utc: Optional[datetime] = None) -> None:
        """Manual-only recovery from KILL_SWITCH_GLOBAL or SHADOW_MODE."""
        if confirm_token != MANUAL_UNLOCK_TOKEN:
            raise PermissionError("Invalid manual unlock token; KILL_SWITCH remains engaged.")
        now = now_utc or datetime.now(timezone.utc)
        iso_year, iso_week, _ = now.isocalendar()
        self.db.save_watchdog_state({
            "peak_equity_usd": current_equity_usd,
            "daily_hwm_usd": current_equity_usd,
            "daily_date": now.strftime("%Y-%m-%d"),
            "weekly_hwm_usd": current_equity_usd,
            "weekly_iso": f"{iso_year}-W{iso_week:02d}",
            "status": "OK",
            "freeze_until_utc": None,
        })

