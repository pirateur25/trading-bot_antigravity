"""Git-friendly Append-Only Point-in-Time JSONL Archive, 48h OI Baseline & Phase 0 Health Gate.

Why JSONL + SQLite WAL?
  - Binary `.sqlite3` files bloat Git history and break merges on GitHub Actions.
  - Append-only JSONL files are lightweight, human-auditable, Point-in-Time immutable,
    and deterministically rebuild the local SQLite WAL database on demand.
  - Compact Hyperliquid OI snapshots build the exact 48h OI baseline required for
    the Layer 1 anti-short-squeeze veto (+40% OI jump in 48h) at $0/month.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from alpha_event_committee.storage.db import CommitteeDB, utc_now_iso


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def load_existing_event_ids(jsonl_path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not jsonl_path.exists():
        return ids
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                eid = rec.get("event_id")
                if eid:
                    ids.add(str(eid))
            except json.JSONDecodeError:
                continue
    return ids


def append_raw_events_jsonl(jsonl_path: Path, events: Iterable[Dict[str, Any]]) -> int:
    """Append deduplicated raw events to JSONL archive. Returns count of newly appended rows."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    seen = load_existing_event_ids(jsonl_path)
    added = 0
    with jsonl_path.open("a", encoding="utf-8") as f:
        for ev in events:
            eid = str(ev["event_id"])
            if eid in seen:
                continue
            seen.add(eid)
            f.write(json.dumps(ev, sort_keys=True, ensure_ascii=True) + "\n")
            added += 1
    return added


def append_hl_snapshot_jsonl(
    jsonl_path: Path,
    hl_perps: Dict[str, Any],
    *,
    snapshot_utc: Optional[str] = None,
    min_vol24_usd: float = 500_000.0,
) -> int:
    """Append one compact Point-in-Time snapshot of liquid Hyperliquid native perps."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    ts = snapshot_utc or utc_now_iso()
    coins: Dict[str, List[float]] = {}
    for coin, snap in sorted(hl_perps.items()):
        vol = float(snap.vol24_usd)
        if vol < min_vol24_usd:
            continue
        # Compact tuple: [mark_px, vol24_usd, oi_usd, funding_hourly]
        coins[coin] = [
            round(float(snap.mark_px), 6),
            round(vol, 1),
            round(float(snap.oi_usd), 1),
            round(float(snap.funding_hourly), 8),
        ]
    record = {"ts_utc": ts, "n_coins": len(coins), "coins": coins}
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n")
    return len(coins)


def compute_oi_change_48h(
    jsonl_path: Path,
    coin: str,
    current_oi_usd: float,
    now_utc: Optional[datetime] = None,
    *,
    min_age_hours: float = 42.0,
    max_age_hours: float = 54.0,
) -> Optional[float]:
    """Compute Point-in-Time 48h OI percentage change from historical snapshots."""
    if not jsonl_path.exists() or current_oi_usd <= 0:
        return None
    now = now_utc or datetime.now(timezone.utc)
    best_dist = float("inf")
    best_old_oi: Optional[float] = None

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                ts = _parse_utc(rec["ts_utc"])
            except Exception:
                continue
            age_h = (now - ts).total_seconds() / 3600.0
            if not (min_age_hours <= age_h <= max_age_hours):
                continue
            coin_vals = (rec.get("coins") or {}).get(coin)
            if not coin_vals or len(coin_vals) < 3:
                continue
            old_oi = float(coin_vals[2])
            if old_oi <= 0:
                continue
            dist = abs(age_h - 48.0)
            if dist < best_dist:
                best_dist = dist
                best_old_oi = old_oi

    if best_old_oi is None:
        return None
    return round((current_oi_usd / best_old_oi) - 1.0, 6)


def sync_jsonl_to_sqlite(jsonl_path: Path, db: CommitteeDB) -> int:
    """Hydrate SQLite WAL raw_events table idempotently from JSONL archive."""
    if not jsonl_path.exists():
        return 0
    inserted = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ok = db.insert_raw_event(
                event_id=rec["event_id"],
                niche=rec["niche"],
                source_type=rec["source_type"],
                source_url=rec["source_url"],
                entity_ticker=rec.get("entity_ticker"),
                published_utc=rec["published_utc"],
                ingested_utc=rec.get("ingested_utc"),
                raw_text=rec["raw_text"],
                metadata=rec.get("metadata") or {},
            )
            if ok:
                inserted += 1
    return inserted


def update_collector_health(
    health_path: Path,
    *,
    run_utc: str,
    run_ok: bool,
    errors: List[str],
    niche_totals: Dict[str, int],
    hl_snapshots_count: int,
) -> Dict[str, Any]:
    """Update Phase 0 continuous-collection health ledger (14-day gate tracker)."""
    health_path.parent.mkdir(parents=True, exist_ok=True)
    if health_path.exists():
        state: Dict[str, Any] = json.loads(health_path.read_text(encoding="utf-8"))
    else:
        state = {
            "first_run_utc": run_utc,
            "last_run_utc": None,
            "total_runs": 0,
            "successful_runs": 0,
            "consecutive_failures": 0,
            "max_gap_hours": 0.0,
            "utc_days_collected": [],
            "day14_notified": False,
            "last_errors": [],
            "niche_totals": {},
            "hl_snapshots_count": 0,
        }

    prev_last = state.get("last_run_utc")
    if prev_last:
        gap_h = max(0.0, (_parse_utc(run_utc) - _parse_utc(prev_last)).total_seconds() / 3600.0)
        state["max_gap_hours"] = round(max(float(state.get("max_gap_hours", 0.0)), gap_h), 3)

    state["last_run_utc"] = run_utc
    state["total_runs"] = int(state.get("total_runs", 0)) + 1
    if run_ok:
        state["successful_runs"] = int(state.get("successful_runs", 0)) + 1
        state["consecutive_failures"] = 0
        days = set(state.get("utc_days_collected", []))
        days.add(run_utc[:10])
        state["utc_days_collected"] = sorted(days)
    else:
        state["consecutive_failures"] = int(state.get("consecutive_failures", 0)) + 1

    state["last_errors"] = errors[:10]
    state["niche_totals"] = niche_totals
    state["hl_snapshots_count"] = hl_snapshots_count

    distinct_days = len(state["utc_days_collected"])
    state["phase0_14d_ready"] = bool(
        distinct_days >= 14
        and float(state["max_gap_hours"]) <= 12.0
        and int(state["consecutive_failures"]) == 0
    )

    health_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return state

