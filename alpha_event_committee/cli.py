"""CLI entry point for Alpha Event Committee (Phase 0 continuous collector + diagnostics).

Subcommands:
  - verify-prereg  : Verify SHA-256 seal of preregistration.json
  - collect-once   : Run Point-in-Time Layer 1 watchers ($0 LLM cost) -> JSONL + SQLite WAL + health
  - sync-db        : Hydrate local SQLite WAL deterministically from Git-tracked JSONL archive
  - phase0-report  : Evaluate the Phase 0 14-day continuous-collection Gate
  - status         : Show local SQLite + archive status
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from alpha_event_committee.config.governance import verify_and_load_preregistration
from alpha_event_committee.ingest.crypto_watcher import CryptoEventWatcher
from alpha_event_committee.ingest.edgar_watcher import EdgarWatcher
from alpha_event_committee.storage.db import CommitteeDB, utc_now_iso
from alpha_event_committee.storage.pit_archive import (
    append_hl_snapshot_jsonl,
    append_raw_events_jsonl,
    sync_jsonl_to_sqlite,
    update_collector_health,
)

DEFAULT_ARCHIVE_DIR = Path(__file__).resolve().parent / "data"


def send_telegram_alert(text_html: str) -> bool:
    """Zero-dependency Telegram alert (used ONLY on collector error or Day-14 gate ready)."""
    token = os.environ.get("BOT_TOKEN", "").strip()
    chat_id = os.environ.get("CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text_html[:4000],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_collect_once(
    *,
    prereg: Dict[str, Any],
    archive_dir: Path,
    db_path: Path,
    edgar_only: bool = False,
    crypto_only: bool = False,
    notify_telegram: bool = False,
) -> Dict[str, Any]:
    archive_dir.mkdir(parents=True, exist_ok=True)
    events_jsonl = archive_dir / "pit_raw_events.jsonl"
    hl_jsonl = archive_dir / "pit_hl_snapshots.jsonl"
    health_json = archive_dir / "collector_health.json"

    run_utc = utc_now_iso()
    errors: List[str] = []
    new_events: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"run_utc": run_utc}

    with CommitteeDB(db_path) as db:
        # Hydrate SQLite from JSONL first so deduplication works even on ephemeral GitHub runners
        sync_jsonl_to_sqlite(events_jsonl, db)

        if not crypto_only:
            try:
                edgar = EdgarWatcher(prereg)
                e_res = edgar.collect_into_db(db)
                new_events.extend(e_res.pop("new_events", []))
                errors.extend(e_res.get("errors", []))
                report["edgar"] = e_res
            except Exception as exc:
                errors.append(f"EDGAR_FATAL: {exc}")
                report["edgar"] = {"error": str(exc)}

        if not edgar_only:
            try:
                crypto = CryptoEventWatcher(prereg)
                c_res = crypto.collect_into_db(db, hl_snapshots_jsonl=hl_jsonl)
                hl_map = c_res.pop("hl_perps_map", {})
                new_events.extend(c_res.pop("new_events", []))
                errors.extend(c_res.get("errors", []))
                hl_coins_saved = append_hl_snapshot_jsonl(hl_jsonl, hl_map, snapshot_utc=run_utc)
                c_res["hl_snapshot_coins_saved"] = hl_coins_saved
                report["crypto"] = c_res
            except Exception as exc:
                errors.append(f"CRYPTO_FATAL: {exc}")
                report["crypto"] = {"error": str(exc)}

        jsonl_added = append_raw_events_jsonl(events_jsonl, new_events)
        niche_totals = {
            "US_SPECIAL_SITUATION": db.count_raw_events("US_SPECIAL_SITUATION"),
            "CRYPTO_DAO_GOV": db.count_raw_events("CRYPTO_DAO_GOV"),
            "CRYPTO_SUPPLY_SHOCK": db.count_raw_events("CRYPTO_SUPPLY_SHOCK"),
        }
        report["archive"] = {
            "jsonl_appended": jsonl_added,
            "events_jsonl_lines": _count_jsonl_lines(events_jsonl),
            "hl_snapshots_count": _count_jsonl_lines(hl_jsonl),
            "niche_totals": niche_totals,
            "monthly_api_spend_usd": db.get_monthly_api_spend(),
        }

    # Fatal only if a top-level watcher crashed completely
    run_ok = not any("FATAL" in e for e in errors)
    health = update_collector_health(
        health_json,
        run_utc=run_utc,
        run_ok=run_ok,
        errors=errors,
        niche_totals=niche_totals,
        hl_snapshots_count=report["archive"]["hl_snapshots_count"],
    )
    report["phase0_health"] = {
        "distinct_utc_days": len(health["utc_days_collected"]),
        "max_gap_hours": health["max_gap_hours"],
        "consecutive_failures": health["consecutive_failures"],
        "phase0_14d_ready": health["phase0_14d_ready"],
    }

    if notify_telegram:
        if not run_ok:
            send_telegram_alert(
                f"<b>[Alpha Event Committee — Phase 0 ERREUR]</b>\n"
                f"UTC: {run_utc}\n"
                f"Erreurs: {'; '.join(errors[:3])}"
            )
        elif health["phase0_14d_ready"] and not health.get("day14_notified", False):
            ok_sent = send_telegram_alert(
                f"<b>[Alpha Event Committee — Phase 0 GATE VALIDÉ (14j)]</b>\n"
                f"Jours collectés: {len(health['utc_days_collected'])}\n"
                f"Gap max: {health['max_gap_hours']}h\n"
                f"US SEC: {niche_totals['US_SPECIAL_SITUATION']} | "
                f"DAO: {niche_totals['CRYPTO_DAO_GOV']} | "
                f"CEX Supply: {niche_totals['CRYPTO_SUPPLY_SHOCK']}\n"
                f"Snapshots HL 48h OI: {health['hl_snapshots_count']}\n"
                f"Prêt pour Phase 1 (Replay Post-Cutoff) !"
            )
            if ok_sent:
                health["day14_notified"] = True
                health_json.write_text(json.dumps(health, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha Event Committee CLI (Phase 0-2)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-prereg", help="Verify SHA-256 seal of preregistration.json")

    p_col = sub.add_parser("collect-once", help="Run Point-in-Time Layer 1 watchers ($0 LLM cost)")
    p_col.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR), help="Directory for JSONL + health files")
    p_col.add_argument("--db", default="", help="Optional SQLite WAL path (defaults to <archive-dir>/committee.sqlite3)")
    p_col.add_argument("--edgar-only", action="store_true")
    p_col.add_argument("--crypto-only", action="store_true")
    p_col.add_argument("--notify-telegram", action="store_true", help="Send Telegram ONLY on error or Day-14 ready")

    p_sync = sub.add_parser("sync-db", help="Rebuild/hydrate SQLite WAL from JSONL archive")
    p_sync.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
    p_sync.add_argument("--db", default="")

    p_rep = sub.add_parser("phase0-report", help="Evaluate 14-day Phase 0 continuous-collection Gate")
    p_rep.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))

    p_st = sub.add_parser("status", help="Show SQLite + archive status")
    p_st.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
    p_st.add_argument("--db", default="")

    args = parser.parse_args()
    prereg = verify_and_load_preregistration()

    if args.cmd == "verify-prereg":
        print(json.dumps({
            "status": "OK",
            "project": prereg["project"],
            "version": prereg["version"],
            "sha256": prereg["_prereg_sha256"],
        }, indent=2))
        return

    archive_dir = Path(args.archive_dir)
    db_path = Path(args.db) if getattr(args, "db", "") else (archive_dir / "committee.sqlite3")

    if args.cmd == "collect-once":
        report = run_collect_once(
            prereg=prereg,
            archive_dir=archive_dir,
            db_path=db_path,
            edgar_only=args.edgar_only,
            crypto_only=args.crypto_only,
            notify_telegram=args.notify_telegram,
        )
        print(json.dumps(report, indent=2))
        return

    if args.cmd == "sync-db":
        with CommitteeDB(db_path) as db:
            added = sync_jsonl_to_sqlite(archive_dir / "pit_raw_events.jsonl", db)
            print(json.dumps({
                "synced_rows": added,
                "US_SPECIAL_SITUATION": db.count_raw_events("US_SPECIAL_SITUATION"),
                "CRYPTO_DAO_GOV": db.count_raw_events("CRYPTO_DAO_GOV"),
                "CRYPTO_SUPPLY_SHOCK": db.count_raw_events("CRYPTO_SUPPLY_SHOCK"),
            }, indent=2))
        return

    if args.cmd == "phase0-report":
        health_path = archive_dir / "collector_health.json"
        if not health_path.exists():
            print(json.dumps({"status": "NO_DATA_YET", "phase0_14d_ready": False}, indent=2))
            return
        health = json.loads(health_path.read_text(encoding="utf-8"))
        days = len(health.get("utc_days_collected", []))
        print(json.dumps({
            "first_run_utc": health.get("first_run_utc"),
            "last_run_utc": health.get("last_run_utc"),
            "distinct_utc_days": days,
            "target_days": 14,
            "progress_pct": round(min(100.0, (days / 14.0) * 100.0), 1),
            "max_gap_hours": health.get("max_gap_hours"),
            "consecutive_failures": health.get("consecutive_failures"),
            "niche_totals": health.get("niche_totals"),
            "hl_snapshots_count": health.get("hl_snapshots_count"),
            "phase0_14d_ready": health.get("phase0_14d_ready", False),
        }, indent=2))
        return

    if args.cmd == "status":
        with CommitteeDB(db_path) as db:
            print(json.dumps({
                "prereg_sha256": prereg["_prereg_sha256"],
                "raw_events_us": db.count_raw_events("US_SPECIAL_SITUATION"),
                "raw_events_dao": db.count_raw_events("CRYPTO_DAO_GOV"),
                "raw_events_supply": db.count_raw_events("CRYPTO_SUPPLY_SHOCK"),
                "monthly_api_spend_usd": db.get_monthly_api_spend(),
                "watchdog": db.load_watchdog_state(),
            }, indent=2))


if __name__ == "__main__":
    main()
