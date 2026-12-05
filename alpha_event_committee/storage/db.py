"""SQLite WAL database layer for Alpha Event Committee.

Tables:
  - raw_events: Point-in-Time ingested primary documents with exact published & ingested UTC.
  - qualified_events: Layer 1 filtered events + extracted grounded facts.
  - forecasts: Layer 2 calibrated forecasts (Champion + shadow Challengers) for Brier scoring.
  - decisions: Layer 3 deterministic quant engine decisions (TRADE / NO_TRADE + veto reason).
  - settled_cash_ledger: IBKR Cash Account T+1 settlement tracker (prevents Good Faith Violations).
  - post_mortems: Closed-taxonomy AdaMAST error classifications after resolution.
  - arena_variants: Champion / Challenger / Hard-Kill status & Hedge weights.
  - api_cost_log: Per-call LLM token and USD spend log for hard $8/month budget enforcement.
  - watchdog_state: Persisted non-LLM equity HWM and circuit-breaker status.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS raw_events (
    event_id TEXT PRIMARY KEY,
    niche TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_url TEXT NOT NULL,
    entity_ticker TEXT,
    published_utc TEXT NOT NULL,
    ingested_utc TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_raw_events_published ON raw_events(published_utc);
CREATE INDEX IF NOT EXISTS idx_raw_events_niche ON raw_events(niche);

CREATE TABLE IF NOT EXISTS qualified_events (
    event_id TEXT PRIMARY KEY REFERENCES raw_events(event_id),
    niche TEXT NOT NULL,
    event_subtype TEXT NOT NULL,
    entity_ticker TEXT NOT NULL,
    base_rate REAL NOT NULL,
    market_implied_prob REAL,
    filter_metrics_json TEXT NOT NULL,
    extracted_json TEXT,
    citation_verified INTEGER NOT NULL DEFAULT 0,
    outcome INTEGER,                -- NULL until resolved; 1 = favorable, 0 = adverse
    resolved_utc TEXT,
    realized_ret_pct REAL
);

CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES raw_events(event_id),
    variant_id TEXT NOT NULL,
    role TEXT NOT NULL,             -- 'CHAMPION' or 'CHALLENGER'
    model_1 TEXT NOT NULL,
    model_2 TEXT NOT NULL,
    p1_raw REAL NOT NULL,
    p2_raw REAL NOT NULL,
    p_raw REAL NOT NULL,
    p_cal REAL NOT NULL,
    p_ref REAL NOT NULL,
    abstain INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL,
    brier_score REAL,               -- filled at resolution
    UNIQUE(event_id, variant_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES raw_events(event_id),
    variant_id TEXT NOT NULL,
    decision TEXT NOT NULL,         -- 'TRADE' or 'NO_TRADE'
    side TEXT,                      -- 'LONG' or 'SHORT'
    veto_reason TEXT,
    ev_net_2x REAL,
    kelly_full REAL,
    kelly_quarter REAL,
    target_notional_usd REAL,
    execution_mode TEXT NOT NULL,   -- 'SHADOW', 'PAPER', 'LIVE'
    created_utc TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS settled_cash_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    broker TEXT NOT NULL,           -- 'IBKR_IRELAND_CASH'
    tx_type TEXT NOT NULL,          -- 'DEPOSIT', 'BUY', 'SELL', 'FEE'
    amount_usd REAL NOT NULL,       -- signed: negative for BUY/FEE, positive for DEPOSIT/SELL
    trade_date TEXT NOT NULL,       -- YYYY-MM-DD
    settle_date TEXT NOT NULL,      -- YYYY-MM-DD (T+1 business day for US equities)
    ref_event_id TEXT,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS post_mortems (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES raw_events(event_id),
    variant_id TEXT NOT NULL,
    error_code TEXT NOT NULL,
    brier_error REAL NOT NULL,
    summary TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arena_variants (
    variant_id TEXT PRIMARY KEY,
    prompt_hash TEXT NOT NULL,
    status TEXT NOT NULL,           -- 'CHAMPION', 'CHALLENGER', 'DEMOTED', 'HARD_KILL'
    hedge_weight REAL NOT NULL,
    consecutive_gepa_rollbacks INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS api_cost_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    month_ym TEXT NOT NULL,         -- YYYY-MM
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    role TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_cached INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_api_cost_month ON api_cost_log(month_ym);

CREATE TABLE IF NOT EXISTS watchdog_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    peak_equity_usd REAL NOT NULL,
    daily_hwm_usd REAL NOT NULL,
    daily_date TEXT NOT NULL,
    weekly_hwm_usd REAL NOT NULL,
    weekly_iso TEXT NOT NULL,
    status TEXT NOT NULL,           -- 'OK', 'FREEZE_24H', 'SHADOW_MODE', 'KILL_SWITCH_GLOBAL'
    freeze_until_utc TEXT,
    updated_utc TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CommitteeDB:
    """Thin, safe SQLite WAL wrapper."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CommitteeDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- Raw Events (Point-in-Time) --
    def insert_raw_event(
        self,
        *,
        event_id: str,
        niche: str,
        source_type: str,
        source_url: str,
        entity_ticker: Optional[str],
        published_utc: str,
        raw_text: str,
        metadata: Optional[Dict[str, Any]] = None,
        ingested_utc: Optional[str] = None,
    ) -> bool:
        """Insert raw event idempotently. Returns True if newly inserted."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO raw_events
            (event_id, niche, source_type, source_url, entity_ticker,
             published_utc, ingested_utc, raw_text, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                niche,
                source_type,
                source_url,
                entity_ticker,
                published_utc,
                ingested_utc or utc_now_iso(),
                raw_text,
                json.dumps(metadata or {}, sort_keys=True),
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def get_raw_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM raw_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return dict(row) if row else None

    def count_raw_events(self, niche: Optional[str] = None) -> int:
        if niche:
            row = self.conn.execute(
                "SELECT COUNT(*) AS c FROM raw_events WHERE niche = ?", (niche,)
            ).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) AS c FROM raw_events").fetchone()
        return int(row["c"])

    # -- API Cost Tracking --
    def log_api_cost(
        self,
        *,
        provider: str,
        model: str,
        role: str,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        tokens_cached: int = 0,
        now_utc: Optional[str] = None,
    ) -> None:
        ts = now_utc or utc_now_iso()
        month_ym = ts[:7]
        self.conn.execute(
            """
            INSERT INTO api_cost_log
            (month_ym, provider, model, role, tokens_in, tokens_cached, tokens_out, cost_usd, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (month_ym, provider, model, role, tokens_in, tokens_cached, tokens_out, cost_usd, ts),
        )
        self.conn.commit()

    def get_monthly_api_spend(self, month_ym: Optional[str] = None) -> float:
        ym = month_ym or utc_now_iso()[:7]
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM api_cost_log WHERE month_ym = ?",
            (ym,),
        ).fetchone()
        return float(row["total"])

    # -- Forecasts & Resolutions --
    def record_forecast(
        self,
        *,
        event_id: str,
        variant_id: str,
        role: str,
        model_1: str,
        model_2: str,
        p1_raw: float,
        p2_raw: float,
        p_raw: float,
        p_cal: float,
        p_ref: float,
        abstain: bool,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO forecasts
            (event_id, variant_id, role, model_1, model_2, p1_raw, p2_raw,
             p_raw, p_cal, p_ref, abstain, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                variant_id,
                role,
                model_1,
                model_2,
                p1_raw,
                p2_raw,
                p_raw,
                p_cal,
                p_ref,
                1 if abstain else 0,
                utc_now_iso(),
            ),
        )
        self.conn.commit()

    def record_decision(
        self,
        *,
        event_id: str,
        variant_id: str,
        decision: str,
        side: Optional[str],
        veto_reason: Optional[str],
        ev_net_2x: Optional[float],
        kelly_full: Optional[float],
        kelly_quarter: Optional[float],
        target_notional_usd: Optional[float],
        execution_mode: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO decisions
            (event_id, variant_id, decision, side, veto_reason, ev_net_2x,
             kelly_full, kelly_quarter, target_notional_usd, execution_mode,
             created_utc, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                variant_id,
                decision,
                side,
                veto_reason,
                ev_net_2x,
                kelly_full,
                kelly_quarter,
                target_notional_usd,
                execution_mode,
                utc_now_iso(),
                json.dumps(details or {}, sort_keys=True),
            ),
        )
        self.conn.commit()

    # -- IBKR T+1 Settled Cash Ledger --
    def add_cash_entry(
        self,
        *,
        broker: str,
        tx_type: str,
        amount_usd: float,
        trade_date: str,
        settle_date: str,
        ref_event_id: Optional[str] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO settled_cash_ledger
            (broker, tx_type, amount_usd, trade_date, settle_date, ref_event_id, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (broker, tx_type, amount_usd, trade_date, settle_date, ref_event_id, utc_now_iso()),
        )
        self.conn.commit()

    def get_cash_balances(self, broker: str, as_of_date: str) -> Dict[str, float]:
        """Compute settled vs unsettled cash for GFV prevention on IBKR Cash Account.

        Outflows (BUY/FEE, negative amount) immediately reduce available settled cash
        on trade_date; inflows (SELL/DEPOSIT, positive amount) become settled only
        when settle_date <= as_of_date.
        """
        rows = self.conn.execute(
            "SELECT amount_usd, trade_date, settle_date FROM settled_cash_ledger WHERE broker = ?",
            (broker,),
        ).fetchall()
        settled = 0.0
        unsettled = 0.0
        for r in rows:
            amt = float(r["amount_usd"])
            if amt < 0:
                if r["trade_date"] <= as_of_date:
                    settled += amt
            else:
                if r["settle_date"] <= as_of_date:
                    settled += amt
                elif r["trade_date"] <= as_of_date:
                    unsettled += amt
        return {
            "settled_cash_usd": round(settled, 4),
            "unsettled_cash_usd": round(unsettled, 4),
            "total_cash_usd": round(settled + unsettled, 4),
        }

    # -- Post-Mortems (AdaMAST) --
    def record_post_mortem(
        self,
        *,
        event_id: str,
        variant_id: str,
        error_code: str,
        brier_error: float,
        summary: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO post_mortems (event_id, variant_id, error_code, brier_error, summary, created_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (event_id, variant_id, error_code, brier_error, summary, utc_now_iso()),
        )
        self.conn.commit()

    def get_error_mode_counts(self, variant_id: Optional[str] = None) -> Dict[str, int]:
        if variant_id:
            rows = self.conn.execute(
                "SELECT error_code, COUNT(*) AS c FROM post_mortems WHERE variant_id = ? GROUP BY error_code",
                (variant_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT error_code, COUNT(*) AS c FROM post_mortems GROUP BY error_code"
            ).fetchall()
        return {str(r["error_code"]): int(r["c"]) for r in rows}

    # -- Watchdog State --
    def save_watchdog_state(self, state: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO watchdog_state
            (id, peak_equity_usd, daily_hwm_usd, daily_date, weekly_hwm_usd,
             weekly_iso, status, freeze_until_utc, updated_utc)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                state["peak_equity_usd"],
                state["daily_hwm_usd"],
                state["daily_date"],
                state["weekly_hwm_usd"],
                state["weekly_iso"],
                state["status"],
                state.get("freeze_until_utc"),
                utc_now_iso(),
            ),
        )
        self.conn.commit()

    def load_watchdog_state(self) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM watchdog_state WHERE id = 1").fetchone()
        return dict(row) if row else None

