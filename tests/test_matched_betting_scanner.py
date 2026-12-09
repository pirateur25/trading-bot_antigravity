"""Tests unitaires pour tools/matched_betting_scanner.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from tools.matched_betting_scanner import (
    format_telegram_report,
    rank_candidates,
    scan_candidates,
)


def _sample_events(now: datetime) -> dict[str, list[dict]]:
    soon = (now + timedelta(hours=5)).isoformat().replace("+00:00", "Z")
    too_soon = (now + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    later = (now + timedelta(hours=18)).isoformat().replace("+00:00", "Z")

    return {
        "basketball_nba": [
            # Strong 2-way opportunity: Winamax 5.00 vs Unibet 1.24 -> TRJ 99.36%, +77.42 EUR
            {
                "id": "nba_1",
                "home_team": "Golden State Warriors",
                "away_team": "Utah Jazz",
                "commence_time": soon,
                "bookmakers": [
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Utah Jazz", "price": 5.00},
                                    {"name": "Golden State Warriors", "price": 1.18},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "unibet_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Utah Jazz", "price": 4.40},
                                    {"name": "Golden State Warriors", "price": 1.24},
                                ],
                            }
                        ],
                    },
                ],
            },
            # Too soon (< 20 min) -> must be ignored!
            {
                "id": "nba_live",
                "home_team": "Boston Celtics",
                "away_team": "Detroit Pistons",
                "commence_time": too_soon,
                "bookmakers": [
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Detroit Pistons", "price": 5.50},
                                    {"name": "Boston Celtics", "price": 1.20},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "betclic_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Detroit Pistons", "price": 5.00},
                                    {"name": "Boston Celtics", "price": 1.25},
                                ],
                            }
                        ],
                    },
                ],
            },
        ],
        "soccer_epl": [
            # 3-way 1N2 + totals (.5 line OK, integer 2.0 line must be ignored!)
            {
                "id": "epl_1",
                "home_team": "Liverpool",
                "away_team": "Sunderland",
                "commence_time": later,
                "bookmakers": [
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Liverpool", "price": 1.24},
                                    {"name": "Draw", "price": 5.20},
                                    {"name": "Sunderland", "price": 9.50},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "point": 4.5, "price": 4.50},
                                    {"name": "Under", "point": 4.5, "price": 1.20},
                                    {"name": "Over", "point": 2.0, "price": 4.50},
                                    {"name": "Under", "point": 2.0, "price": 1.25},
                                ],
                            },
                        ],
                    },
                    {
                        "key": "betclic_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Liverpool", "price": 1.32},
                                    {"name": "Draw", "price": 4.80},
                                    {"name": "Sunderland", "price": 10.00},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "point": 4.5, "price": 4.10},
                                    {"name": "Under", "point": 4.5, "price": 1.25},
                                    {"name": "Over", "point": 2.0, "price": 4.10},
                                    {"name": "Under", "point": 2.0, "price": 1.28},
                                ],
                            },
                        ],
                    },
                ],
            }
        ],
    }


def test_rank_candidates_cash_winamax_vs_any() -> None:
    now = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)
    cands = rank_candidates(
        events_by_sport=_sample_events(now),
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="any_fr",
        max_capital=600.0,
        min_trj=93.0,
        now_utc=now,
    )
    # nba_live must be filtered out; top candidate must be nba_1 (+77.42 EUR)
    assert len(cands) == 2
    assert all(c.event_id != "nba_live" for c in cands)
    assert cands[0].event_id == "nba_1"
    assert cands[0].bonus_book == "winamax_fr"
    assert cands[0].hedge_legs[0][0] == "unibet_fr"
    assert abs(cands[0].result.guaranteed_profit - 77.42) <= 0.02
    assert cands[0].o2_target_2way is not None

    # Second candidate is epl_1 (totals 4.5 @ 4.50 vs 1.25 -> TRJ 97.83% > 3-way 1N2, integer 2.0 ignored)
    assert cands[1].event_id == "epl_1"
    assert cands[1].market_type == "totals_2way"
    assert "4.5" in cands[1].market_desc


def test_rank_candidates_never_hedges_on_same_bookmaker() -> None:
    now = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)
    cands = rank_candidates(
        events_by_sport=_sample_events(now),
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="winamax_fr",
        now_utc=now,
    )
    assert cands == []


def test_rank_candidates_fb_refund_and_freebet() -> None:
    now = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)
    # Unibet as bonus, Winamax as hedge (Wave 1/2 real workflow!)
    cands_fb = rank_candidates(
        events_by_sport=_sample_events(now),
        mode="freebet",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="unibet_fr",
        now_utc=now,
    )
    assert len(cands_fb) == 1
    assert cands_fb[0].result.guaranteed_profit > 75.0

    cands_fbr = rank_candidates(
        events_by_sport=_sample_events(now),
        mode="fb-refund",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="unibet_fr",
        tau=0.70,
        now_utc=now,
    )
    assert len(cands_fbr) == 1
    assert abs(cands_fbr[0].result.guaranteed_profit - 53.22) <= 0.05


def test_format_telegram_report_clean_and_bounded() -> None:
    now = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)
    cands = rank_candidates(
        events_by_sport=_sample_events(now),
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="any_fr",
        now_utc=now,
    )
    msg = format_telegram_report(
        candidates=cands,
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="any_fr",
        sports_scanned=["basketball_nba", "soccer_epl"],
        requests_remaining="493",
    )
    assert "[SCANNER MATCHED BETTING ANJ]" in msg
    assert "+77.42 EUR GARANTI" in msg
    assert "Golden State Warriors vs Utah Jazz" in msg
    assert "493 req." in msg
    assert len(msg) <= 4000


def test_v11_spreads_half_point_only_and_120h_window() -> None:
    now = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    weekend = (now + timedelta(hours=96)).isoformat().replace("+00:00", "Z")
    events = {
        "basketball_nba": [
            {
                "id": "nba_spread",
                "home_team": "New York Knicks",
                "away_team": "Chicago Bulls",
                "commence_time": weekend,
                "bookmakers": [
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    # Valid .5 pair
                                    {"name": "Chicago Bulls", "point": -3.5, "price": 4.80},
                                    {"name": "New York Knicks", "point": 3.5, "price": 1.18},
                                    # Integer push line -> must be ignored!
                                    {"name": "Chicago Bulls", "point": -4.0, "price": 5.20},
                                    {"name": "New York Knicks", "point": 4.0, "price": 1.25},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "unibet_fr",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    {"name": "Chicago Bulls", "point": -3.5, "price": 4.40},
                                    {"name": "New York Knicks", "point": 3.5, "price": 1.23},
                                    {"name": "Chicago Bulls", "point": -4.0, "price": 4.90},
                                    {"name": "New York Knicks", "point": 4.0, "price": 1.26},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
    }
    # Default max_hours=120 catches weekend (+96h)
    cands, fallback, stats = scan_candidates(
        events_by_sport=events,
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="unibet_fr",
        min_trj=93.0,
        now_utc=now,
    )
    assert len(cands) == 1
    assert cands[0].market_type == "spreads_2way"
    assert "+3.5" in cands[0].market_desc
    assert stats.events_in_window == 1
    assert stats.events_with_books == 1
    assert stats.best_trj_seen > 97.0


def test_v11_fallback_and_stats_when_below_min_trj() -> None:
    now = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    # Require impossible min_trj=99.9 -> 0 candidates, but fallback top 3 populated!
    cands, fallback, stats = scan_candidates(
        events_by_sport=_sample_events(now),
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="any_fr",
        min_trj=99.9,
        now_utc=now,
    )
    assert cands == []
    assert len(fallback) == 2
    assert stats.events_in_window == 2
    assert stats.best_trj_seen > 99.0

    msg = format_telegram_report(
        candidates=cands,
        fallback_candidates=fallback,
        stats=stats,
        min_trj=99.9,
        mode="cash",
        stake=100.0,
        bonus_book="winamax_fr",
        hedge_book="any_fr",
        sports_scanned=["basketball_nba", "soccer_epl"],
        requests_remaining="486",
    )
    assert "Meilleur TRJ :" in msg
    assert "[SOUS SEUIL]" in msg
    assert "Golden State Warriors vs Utah Jazz" in msg


def test_v12_display_sport_competition_date_and_double_chance_hint() -> None:
    now = datetime(2026, 12, 9, 16, 0, tzinfo=timezone.utc)
    # Saturday 12/12/2026 14:30 UTC = 15:30 Paris
    kickoff = datetime(2026, 12, 12, 14, 30, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    events = {
        "soccer_germany_bundesliga": [
            {
                "id": "bund_1",
                "sport_title": "Bundesliga - Germany",
                "home_team": "1. FC Köln",
                "away_team": "RB Leipzig",
                "commence_time": kickoff,
                "bookmakers": [
                    {
                        "key": "pmu_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "1. FC Köln", "price": 3.70},
                                    {"name": "RB Leipzig", "price": 1.75},
                                    {"name": "Draw", "price": 3.80},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "1. FC Köln", "price": 3.55},
                                    {"name": "RB Leipzig", "price": 1.80},
                                    {"name": "Draw", "price": 4.00},
                                ],
                            }
                        ],
                    },
                ],
            }
        ],
        "basketball_nba": [
            # 2-way NBA underdog at 3.10 (previously filtered out by min_odds=3.50!)
            {
                "id": "nba_310",
                "home_team": "Miami Heat",
                "away_team": "Orlando Magic",
                "commence_time": kickoff,
                "bookmakers": [
                    {
                        "key": "pmu_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Orlando Magic", "price": 3.10},
                                    {"name": "Miami Heat", "price": 1.32},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "winamax_fr",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Orlando Magic", "price": 2.95},
                                    {"name": "Miami Heat", "price": 1.44},
                                ],
                            }
                        ],
                    },
                ],
            }
        ],
    }

    cands, fallback, _ = scan_candidates(
        events_by_sport=events,
        mode="cash",
        stake=100.0,
        bonus_book="pmu_fr",
        hedge_book="winamax_fr",
        min_trj=92.5,
        now_utc=now,
    )
    assert len(cands) == 2
    assert {c.event_id for c in cands} == {"bund_1", "nba_310"}

    msg = format_telegram_report(
        candidates=cands,
        mode="cash",
        stake=100.0,
        bonus_book="pmu_fr",
        hedge_book="winamax_fr",
        sports_scanned=["soccer_germany_bundesliga", "basketball_nba"],
        requests_remaining="325",
    )
    assert "Sport   : Football | Allemagne - Bundesliga" in msg
    assert "Sport   : Basketball | USA - NBA" in msg
    assert "Date    : Sam 12/12/2026 a 15h30 (Paris)" in msg
    assert "Prolongations incluses" in msg
    assert "Match nul" in msg
    assert "Astuce Double Chance (Winamax)" in msg
    assert "> 1.24" in msg

