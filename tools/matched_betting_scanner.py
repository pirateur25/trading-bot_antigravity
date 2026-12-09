#!/usr/bin/env python3
"""
Scanner automatique Matched Betting ANJ (France) via The Odds API v4 + Telegram.

Zero dependance externe (Python stdlib uniquement).
Utilise l'API officielle The Odds API v4 (tier gratuit = 500 credits/mois, region=fr :
winamax_fr, pmu_fr, unibet_fr, betclic_fr, netbet_fr) et reutilise les formules exactes
de tools/matched_betting_anj.py pour classer les meilleurs paris par gain net garanti.

Variables d'environnement :
  ODDS_API_KEY          : cle API gratuite The Odds API (https://the-odds-api.com)
  TELEGRAM_BOT_TOKEN    : token Telegram (fallback automatique sur BOT_TOKEN)
  TELEGRAM_CHAT_ID      : chat ID Telegram (fallback automatique sur CHAT_ID)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Support execution both as `python3 tools/matched_betting_scanner.py` and as package import
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.matched_betting_anj import (  # noqa: E402
    DutchResult,
    calc_cash_refund,
    calc_freebet_refund,
    calc_freebet_snr,
    calc_qualifying_doubled,
)

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
PARIS_TZ = ZoneInfo("Europe/Paris")

FR_BOOKMAKER_LABELS: dict[str, str] = {
    "winamax_fr": "Winamax",
    "pmu_fr": "PMU",
    "unibet_fr": "Unibet",
    "betclic_fr": "Betclic",
    "netbet_fr": "NetBet",
}

SPORT_LABELS: dict[str, str] = {
    "soccer_epl": "Premier League",
    "soccer_france_ligue_one": "Ligue 1",
    "soccer_spain_la_liga": "La Liga",
    "soccer_italy_serie_a": "Serie A",
    "soccer_germany_bundesliga": "Bundesliga",
    "soccer_uefa_champs_league": "Ligue des Champions",
    "soccer_uefa_europa_league": "Ligue Europa",
    "soccer_uefa_europa_conference_league": "Ligue Conference",
    "basketball_nba": "NBA",
    "basketball_euroleague": "EuroLeague",
    "icehockey_nhl": "NHL",
}

SPORT_DETAILS: dict[str, tuple[str, str]] = {
    "soccer_epl": ("Football", "Angleterre - Premier League"),
    "soccer_france_ligue_one": ("Football", "France - Ligue 1"),
    "soccer_spain_la_liga": ("Football", "Espagne - La Liga"),
    "soccer_italy_serie_a": ("Football", "Italie - Serie A"),
    "soccer_germany_bundesliga": ("Football", "Allemagne - Bundesliga"),
    "soccer_uefa_champs_league": ("Football", "Europe - Ligue des Champions (UEFA)"),
    "soccer_uefa_europa_league": ("Football", "Europe - Ligue Europa (UEFA)"),
    "soccer_uefa_europa_conference_league": ("Football", "Europe - Ligue Conference (UEFA)"),
    "basketball_nba": ("Basketball", "USA - NBA"),
    "basketball_euroleague": ("Basketball", "Europe - EuroLeague"),
    "icehockey_nhl": ("Hockey sur glace", "USA/Canada - NHL"),
}

FR_WEEKDAYS: tuple[str, ...] = ("Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim")

SPORT_PRESETS: dict[str, tuple[str, ...]] = {
    "top_fr": (
        "soccer_epl",
        "soccer_france_ligue_one",
        "soccer_spain_la_liga",
        "soccer_italy_serie_a",
        "soccer_germany_bundesliga",
        "soccer_uefa_champs_league",
        "basketball_nba",
    ),
    "top_fr_plus": (
        "soccer_epl",
        "soccer_france_ligue_one",
        "soccer_spain_la_liga",
        "soccer_italy_serie_a",
        "soccer_germany_bundesliga",
        "soccer_uefa_champs_league",
        "soccer_uefa_europa_league",
        "basketball_nba",
        "basketball_euroleague",
        "icehockey_nhl",
    ),
    "football": (
        "soccer_epl",
        "soccer_france_ligue_one",
        "soccer_spain_la_liga",
        "soccer_italy_serie_a",
        "soccer_germany_bundesliga",
        "soccer_uefa_champs_league",
        "soccer_uefa_europa_league",
        "soccer_uefa_europa_conference_league",
    ),
    "two_way": (
        "basketball_nba",
        "basketball_euroleague",
        "icehockey_nhl",
    ),
    "all": (
        "soccer_epl",
        "soccer_france_ligue_one",
        "soccer_spain_la_liga",
        "soccer_italy_serie_a",
        "soccer_germany_bundesliga",
        "soccer_uefa_champs_league",
        "soccer_uefa_europa_league",
        "soccer_uefa_europa_conference_league",
        "basketball_nba",
        "basketball_euroleague",
        "icehockey_nhl",
    ),
}


@dataclass(frozen=True)
class CandidateBet:
    sport_key: str
    event_id: str
    match_label: str
    commence_utc: datetime
    market_type: str  # "h2h_2way", "h2h_3way", "totals_2way", "spreads_2way"
    market_desc: str
    bonus_book: str
    bonus_outcome: str
    hedge_legs: tuple[tuple[str, str, float, float], ...]  # (book_key, outcome_name, odd, stake)
    result: DutchResult
    o2_target_2way: float | None = None  # Min O2 for off-API 2-way hedge (e.g. CircusBet)
    sport_title: str = ""  # Exact competition title from The Odds API when provided


@dataclass
class ScanStats:
    events_total: int = 0
    events_in_window: int = 0
    events_with_books: int = 0
    candidates_evaluated: int = 0
    best_trj_seen: float = 0.0


def _book_name(key: str) -> str:
    return FR_BOOKMAKER_LABELS.get(key, key)


def _sport_name(key: str) -> str:
    return SPORT_LABELS.get(key, key)


def _sport_and_competition(sport_key: str, sport_title: str = "") -> tuple[str, str]:
    if sport_key in SPORT_DETAILS:
        return SPORT_DETAILS[sport_key]
    if sport_key.startswith("soccer_"):
        cat = "Football"
    elif sport_key.startswith("basketball_"):
        cat = "Basketball"
    elif sport_key.startswith("tennis_"):
        cat = "Tennis"
    elif sport_key.startswith("icehockey_"):
        cat = "Hockey sur glace"
    elif sport_key.startswith("rugby"):
        cat = "Rugby"
    else:
        cat = "Sport"
    comp = sport_title.strip() or _sport_name(sport_key)
    return cat, comp


def _outcome_label_fr(name: str) -> str:
    return "Match nul" if name.strip().lower() == "draw" else name


def _format_paris_datetime(dt_utc: datetime) -> str:
    dt_p = dt_utc.astimezone(PARIS_TZ)
    day_fr = FR_WEEKDAYS[dt_p.weekday()]
    return f"{day_fr} {dt_p.strftime('%d/%m/%Y')} a {dt_p.strftime('%Hh%M')} (Paris)"


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _evaluate_mode(
    mode: str,
    stake: float,
    odds1: float,
    hedge_odds: list[float],
    tau: float,
    round_step: float,
) -> DutchResult:
    if mode == "cash":
        return calc_cash_refund(stake1=stake, odds1=odds1, hedge_odds=hedge_odds, round_step=round_step)
    if mode == "freebet":
        return calc_freebet_snr(freebet=stake, odds1=odds1, hedge_odds=hedge_odds, round_step=round_step)
    if mode == "fb-refund":
        return calc_freebet_refund(
            stake1=stake, odds1=odds1, hedge_odds=hedge_odds, tau=tau, round_step=round_step
        )
    if mode == "qualify":
        return calc_qualifying_doubled(
            stake1=stake, odds1=odds1, hedge_odds=hedge_odds, tau=tau, round_step=round_step
        )
    raise ValueError(f"Mode inconnu : {mode}")


def _compute_off_api_o2_threshold(
    mode: str,
    stake: float,
    odds1: float,
    tau: float,
    target_profit_ratio: float = 0.60,
) -> float | None:
    """
    Calcule la cote minimale O2 (en 2 issues, ex. Double Chance ou Vainqueur sur CircusBet)
    necessaire pour atteindre au moins `target_profit_ratio * stake` (ou -3% en qualify).
    """
    if mode == "cash":
        target = stake * target_profit_ratio
        denom = stake * (odds1 - 1.0) - target
        if denom <= 0:
            return None
        return round((stake * odds1 - stake) / denom, 3)
    if mode == "freebet":
        target = stake * 0.65
        denom = stake * (odds1 - 1.0) - target
        if denom <= 0:
            return None
        return round(stake * (odds1 - 1.0) / denom, 3)
    if mode == "fb-refund":
        target = stake * 0.48
        denom = stake * (odds1 - 1.0) - target
        if denom <= 0:
            return None
        return round((stake * odds1 - stake * tau) / denom, 3)
    if mode == "qualify":
        # Qualifying loss <= 3.5% of stake
        max_loss = stake * 0.035
        denom = stake * (odds1 - 1.0) + max_loss
        if denom <= 0:
            return None
        return round((stake * odds1) / denom, 3)
    return None


def _extract_event_candidates(
    event: dict[str, Any],
    sport_key: str,
    mode: str,
    stake: float,
    bonus_book: str,
    hedge_book: str,
    min_odds: float,
    max_odds: float,
    max_capital: float,
    min_trj: float,
    tau: float,
    round_step: float,
    now_utc: datetime,
    min_lead_minutes: int,
    max_hours: int,
    stats: ScanStats | None = None,
    fallback_out: list[CandidateBet] | None = None,
) -> list[CandidateBet]:
    if stats is not None:
        stats.events_total += 1
    commence_raw = event.get("commence_time")
    if not commence_raw:
        return []
    commence_utc = _parse_iso_utc(commence_raw)
    if commence_utc < now_utc + timedelta(minutes=min_lead_minutes):
        return []
    if commence_utc > now_utc + timedelta(hours=max_hours):
        return []

    if stats is not None:
        stats.events_in_window += 1

    home = str(event.get("home_team", "")).strip()
    away = str(event.get("away_team", "")).strip()
    match_label = f"{home} vs {away}"
    event_id = str(event.get("id", f"{sport_key}:{match_label}"))
    sport_title = str(event.get("sport_title", "")).strip()

    bookmakers = event.get("bookmakers") or []
    if len(bookmakers) < 2:
        return []

    # Collect per-market quotes:
    # For h2h:     key = ("h2h", None)        -> {book_key: {outcome_name: price}}
    # For totals:  key = ("totals", pt_float) -> {book_key: {"Over": price, "Under": price}}
    # For spreads: key = ("spreads", home_pt) -> {book_key: {"Home (+X.5)": price, "Away (-X.5)": price}}
    market_books: dict[tuple[str, float | None], dict[str, dict[str, float]]] = {}

    for bm in bookmakers:
        bkey = str(bm.get("key", "")).strip()
        if not bkey:
            continue
        for mkt in bm.get("markets") or []:
            mkey = str(mkt.get("key", "")).strip()
            outcomes = mkt.get("outcomes") or []
            if mkey == "h2h":
                if len(outcomes) not in (2, 3):
                    continue
                prices: dict[str, float] = {}
                valid = True
                for oc in outcomes:
                    name = str(oc.get("name", "")).strip()
                    try:
                        price = float(oc.get("price"))
                    except (TypeError, ValueError):
                        valid = False
                        break
                    if not name or price <= 1.0:
                        valid = False
                        break
                    prices[name] = price
                if valid and len(prices) in (2, 3):
                    market_books.setdefault(("h2h", None), {})[bkey] = prices
            elif mkey == "totals":
                by_point: dict[float, dict[str, float]] = {}
                for oc in outcomes:
                    name = str(oc.get("name", "")).strip()
                    pt = oc.get("point")
                    try:
                        price = float(oc.get("price"))
                        pt_f = float(pt)
                    except (TypeError, ValueError):
                        continue
                    if name in ("Over", "Under") and price > 1.0:
                        # Avoid integer lines (push risk) -> keep only .5 lines!
                        if abs(pt_f - round(pt_f)) < 1e-6:
                            continue
                        by_point.setdefault(pt_f, {})[name] = price
                for pt_f, pair in by_point.items():
                    if len(pair) == 2:
                        market_books.setdefault(("totals", pt_f), {})[bkey] = pair
            elif mkey == "spreads":
                # Keep only strict complementary .5 pairs (home_pt == -away_pt)
                home_quotes: dict[float, float] = {}
                away_quotes: dict[float, float] = {}
                for oc in outcomes:
                    name = str(oc.get("name", "")).strip()
                    pt = oc.get("point")
                    try:
                        price = float(oc.get("price"))
                        pt_f = float(pt)
                    except (TypeError, ValueError):
                        continue
                    if price <= 1.0 or abs(pt_f - round(pt_f)) < 1e-6:
                        continue
                    if name == home:
                        home_quotes[pt_f] = price
                    elif name == away:
                        away_quotes[pt_f] = price
                for h_pt, h_price in home_quotes.items():
                    a_pt = round(-h_pt, 2)
                    if a_pt in away_quotes:
                        pair = {
                            f"{home} ({h_pt:+g})": h_price,
                            f"{away} ({a_pt:+g})": away_quotes[a_pt],
                        }
                        market_books.setdefault(("spreads", h_pt), {})[bkey] = pair

    candidates: list[CandidateBet] = []
    event_had_valid_books = False

    for (mkey, pt_val), books_map in market_books.items():
        if len(books_map) < 2:
            continue

        # Determine which bookmakers can act as bonus_book
        bonus_candidates = (
            [bonus_book] if (bonus_book != "any_fr" and bonus_book in books_map) else (
                list(books_map.keys()) if bonus_book == "any_fr" else []
            )
        )
        if not bonus_candidates:
            continue

        for b_book in bonus_candidates:
            b_prices = books_map[b_book]
            outcome_names = list(b_prices.keys())
            n_outcomes = len(outcome_names)
            if n_outcomes not in (2, 3):
                continue

            # Allowed hedge bookmakers (NEVER the same bookmaker as bonus_book!)
            if hedge_book == "any_fr":
                allowed_hedges = [k for k in books_map.keys() if k != b_book]
            else:
                if hedge_book == b_book or hedge_book not in books_map:
                    continue
                allowed_hedges = [hedge_book]

            if not allowed_hedges:
                continue

            event_had_valid_books = True

            for oc1 in outcome_names:
                o1 = b_prices[oc1]
                if not (min_odds <= o1 <= max_odds):
                    continue

                other_outcomes = [o for o in outcome_names if o != oc1]
                # For each complementary outcome, pick the BEST odd among allowed_hedges
                best_hedge_picks: list[tuple[str, str, float]] = []
                possible = True
                for oc_h in other_outcomes:
                    best_b = ""
                    best_p = 0.0
                    for hb in allowed_hedges:
                        p = books_map[hb].get(oc_h, 0.0)
                        if p > best_p:
                            best_p = p
                            best_b = hb
                    if best_p <= 1.0 or not best_b:
                        possible = False
                        break
                    best_hedge_picks.append((best_b, oc_h, best_p))

                if not possible:
                    continue

                hedge_odds = [p for _, _, p in best_hedge_picks]
                try:
                    res = _evaluate_mode(
                        mode=mode,
                        stake=stake,
                        odds1=o1,
                        hedge_odds=hedge_odds,
                        tau=tau,
                        round_step=round_step,
                    )
                except ValueError:
                    continue

                if stats is not None:
                    stats.candidates_evaluated += 1
                    if res.trj_pct > stats.best_trj_seen:
                        stats.best_trj_seen = res.trj_pct

                if max_capital > 0.0 and res.total_capital_required > max_capital:
                    continue
                if mode != "qualify" and res.guaranteed_profit <= 0.0:
                    continue

                hedge_legs = tuple(
                    (hb, oc_h, odd_h, s_h)
                    for (hb, oc_h, odd_h), s_h in zip(best_hedge_picks, res.hedge_stakes)
                )

                if mkey == "totals" and pt_val is not None:
                    market_type = "totals_2way"
                    market_desc = f"Total {pt_val:g} (Plus/Moins)"
                elif mkey == "spreads" and pt_val is not None:
                    market_type = "spreads_2way"
                    market_desc = f"Handicap {pt_val:+g} (2 issues)"
                elif n_outcomes == 2:
                    market_type = "h2h_2way"
                    if sport_key.startswith(("basketball_", "icehockey_")):
                        market_desc = "Vainqueur (2 issues — Prolongations incluses)"
                    else:
                        market_desc = "Vainqueur (2 issues)"
                else:
                    market_type = "h2h_3way"
                    market_desc = "1N2 (3 issues — 90 min temps reglementaire)"

                o2_thresh = _compute_off_api_o2_threshold(mode, stake, o1, tau)

                cand = CandidateBet(
                    sport_key=sport_key,
                    event_id=event_id,
                    match_label=match_label,
                    commence_utc=commence_utc,
                    market_type=market_type,
                    market_desc=market_desc,
                    bonus_book=b_book,
                    bonus_outcome=oc1,
                    hedge_legs=hedge_legs,
                    result=res,
                    o2_target_2way=o2_thresh,
                    sport_title=sport_title,
                )

                if res.trj_pct >= min_trj:
                    candidates.append(cand)
                elif fallback_out is not None:
                    fallback_out.append(cand)

    if event_had_valid_books and stats is not None:
        stats.events_with_books += 1

    return candidates


def _dedupe_top(cands: list[CandidateBet], limit: int) -> list[CandidateBet]:
    cands.sort(
        key=lambda c: (
            c.result.guaranteed_profit,
            c.result.trj_pct,
            -c.result.total_capital_required,
        ),
        reverse=True,
    )
    deduped: list[CandidateBet] = []
    seen_events: set[str] = set()
    for cand in cands:
        if cand.event_id in seen_events:
            continue
        seen_events.add(cand.event_id)
        deduped.append(cand)
        if len(deduped) >= limit:
            break
    return deduped


def scan_candidates(
    events_by_sport: dict[str, list[dict[str, Any]]],
    mode: str = "cash",
    stake: float = 100.0,
    bonus_book: str = "winamax_fr",
    hedge_book: str = "any_fr",
    min_odds: float | None = None,
    max_odds: float | None = None,
    max_capital: float = 600.0,
    min_trj: float = 93.0,
    tau: float = 0.70,
    round_step: float = 0.01,
    now_utc: datetime | None = None,
    min_lead_minutes: int = 20,
    max_hours: int = 120,
    top_n: int = 5,
    fallback_n: int = 3,
) -> tuple[list[CandidateBet], list[CandidateBet], ScanStats]:
    """Retourne (candidates >= min_trj, fallback_top_n sous min_trj, stats)."""
    ref_now = now_utc or datetime.now(timezone.utc)
    if min_odds is None:
        if mode == "qualify":
            min_odds = 1.70
        elif mode == "freebet":
            min_odds = 4.00
        else:
            min_odds = 2.60
    if max_odds is None:
        max_odds = 2.50 if mode == "qualify" else 8.00

    stats = ScanStats()
    all_cands: list[CandidateBet] = []
    all_fallback: list[CandidateBet] = []

    for sport_key, events in events_by_sport.items():
        for ev in events:
            all_cands.extend(
                _extract_event_candidates(
                    event=ev,
                    sport_key=sport_key,
                    mode=mode,
                    stake=stake,
                    bonus_book=bonus_book,
                    hedge_book=hedge_book,
                    min_odds=min_odds,
                    max_odds=max_odds,
                    max_capital=max_capital,
                    min_trj=min_trj,
                    tau=tau,
                    round_step=round_step,
                    now_utc=ref_now,
                    min_lead_minutes=min_lead_minutes,
                    max_hours=max_hours,
                    stats=stats,
                    fallback_out=all_fallback,
                )
            )

    return _dedupe_top(all_cands, top_n), _dedupe_top(all_fallback, fallback_n), stats


def rank_candidates(
    events_by_sport: dict[str, list[dict[str, Any]]],
    mode: str = "cash",
    stake: float = 100.0,
    bonus_book: str = "winamax_fr",
    hedge_book: str = "any_fr",
    min_odds: float | None = None,
    max_odds: float | None = None,
    max_capital: float = 600.0,
    min_trj: float = 93.0,
    tau: float = 0.70,
    round_step: float = 0.01,
    now_utc: datetime | None = None,
    min_lead_minutes: int = 20,
    max_hours: int = 120,
    top_n: int = 5,
) -> list[CandidateBet]:
    """Filtre et classe les meilleurs paris par gain net garanti decroissant (1 meilleur pari/match)."""
    cands, _, _ = scan_candidates(
        events_by_sport=events_by_sport,
        mode=mode,
        stake=stake,
        bonus_book=bonus_book,
        hedge_book=hedge_book,
        min_odds=min_odds,
        max_odds=max_odds,
        max_capital=max_capital,
        min_trj=min_trj,
        tau=tau,
        round_step=round_step,
        now_utc=now_utc,
        min_lead_minutes=min_lead_minutes,
        max_hours=max_hours,
        top_n=top_n,
    )
    return cands


def fetch_odds_for_sport(
    api_key: str,
    sport_key: str,
    markets: str = "h2h",
    regions: str = "fr",
    timeout: int = 15,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Appelle The Odds API v4 pour un sport donne (cout: 1 credit par marche en region=fr)."""
    params = urllib.parse.urlencode(
        {
            "apiKey": api_key,
            "regions": regions,
            "markets": markets,
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
    )
    url = f"{ODDS_API_BASE}/sports/{urllib.parse.quote(sport_key)}/odds/?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "anj-matched-betting-scanner/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, list):
                return [], headers
            return payload, headers
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code == 404:
            # Sport not currently in season / unknown -> skip gracefully
            return [], {}
        raise RuntimeError(f"Erreur HTTP {exc.code} sur {sport_key} : {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Erreur reseau sur {sport_key} : {exc}") from exc


def _format_candidate_block(idx: int, c: CandidateBet, hedge_book: str, tag: str = "") -> list[str]:
    dt_paris_full = _format_paris_datetime(c.commence_utc)
    sport_cat, comp_label = _sport_and_competition(c.sport_key, c.sport_title)
    r = c.result
    prefix = f"#{idx}{tag}"
    block = [
        f"{prefix} | +{r.guaranteed_profit:.2f} EUR GARANTI | TRJ {r.trj_pct:.2f}% | Cap {r.total_capital_required:.0f} EUR",
        f"  Sport   : {sport_cat} | {comp_label}",
        f"  Match   : {c.match_label}",
        f"  Date    : {dt_paris_full}",
        f"  Marche  : {c.market_desc}",
        f"  -> BONUS ({_book_name(c.bonus_book)}) : {r.stake1:.2f} EUR sur {_outcome_label_fr(c.bonus_outcome)} @ {r.odds1:.2f}",
    ]
    for h_book, h_oc, h_odd, h_stake in c.hedge_legs:
        block.append(
            f"  -> COUV ({_book_name(h_book)}) : {h_stake:.2f} EUR sur {_outcome_label_fr(h_oc)} @ {h_odd:.2f}"
        )
    if c.market_type == "h2h_3way" and len(c.hedge_legs) == 2:
        oc_a, odd_a = _outcome_label_fr(c.hedge_legs[0][1]), c.hedge_legs[0][2]
        oc_b, odd_b = _outcome_label_fr(c.hedge_legs[1][1]), c.hedge_legs[1][2]
        dc_equiv = 1.0 / ((1.0 / odd_a) + (1.0 / odd_b))
        h_name = _book_name(hedge_book) if hedge_book != "any_fr" else "couv."
        block.append(
            f'  -> Astuce Double Chance ({h_name}) : si "{oc_a} ou {oc_b}" > {dc_equiv:.2f}, prends la DC (plus rentable !)'
        )
    if c.o2_target_2way is not None and hedge_book == "any_fr":
        block.append(
            f"  (Info hors-API ex. CircusBet en 2 issues : viser O2 >= {c.o2_target_2way:.2f})"
        )
    block.append("")
    return block


def format_telegram_report(
    candidates: list[CandidateBet],
    mode: str,
    stake: float,
    bonus_book: str,
    hedge_book: str,
    sports_scanned: list[str],
    requests_remaining: str | None = None,
    errors: list[str] | None = None,
    stats: ScanStats | None = None,
    fallback_candidates: list[CandidateBet] | None = None,
    min_trj: float | None = None,
) -> str:
    mode_labels = {
        "cash": "Mode 1 (1er pari CASH)",
        "freebet": "Mode 2 (Freebet SNR)",
        "fb-refund": "Mode 3 (1er pari FB)",
        "qualify": "Mode 4 (Qualifiant / Double)",
    }
    now_paris = datetime.now(PARIS_TZ).strftime("%d/%m %H:%M")
    b_lbl = "Tous FR" if bonus_book == "any_fr" else _book_name(bonus_book)
    h_lbl = "Meilleur FR" if hedge_book == "any_fr" else _book_name(hedge_book)

    lines: list[str] = [
        f"[SCANNER MATCHED BETTING ANJ] {now_paris} Paris",
        f"Config : {mode_labels.get(mode, mode)} | {stake:.0f} EUR | Bonus={b_lbl} -> Couv={h_lbl}",
        f"Ligues ({len(sports_scanned)}) : {', '.join(_sport_name(s) for s in sports_scanned)}",
    ]
    if stats is not None:
        best_str = f"{stats.best_trj_seen:.2f}%" if stats.best_trj_seen > 0 else "N/A"
        lines.append(
            f"Scan : {stats.events_in_window} matchs en fenetre ({stats.events_with_books} avec cotes FR, "
            f"{stats.candidates_evaluated} combos) | Meilleur TRJ : {best_str}"
        )
    lines.append("")

    if candidates:
        for idx, c in enumerate(candidates, start=1):
            lines.extend(_format_candidate_block(idx, c, hedge_book))
    elif fallback_candidates:
        seuil = f"{min_trj:.1f}%" if min_trj is not None else "seuil"
        lines.append(
            f"Aucun pari >= {seuil} TRJ pour l'instant. Top {len(fallback_candidates)} du moment (sous seuil) :"
        )
        lines.append("")
        for idx, c in enumerate(fallback_candidates, start=1):
            lines.extend(_format_candidate_block(idx, c, hedge_book, tag=" [SOUS SEUIL]"))
    else:
        lines.append("Aucun pari eligible trouve sur cette fenetre (cotes / capital / bookmakers).")
        lines.append("Conseil : relancer 2-3h avant les gros matchs ou elargir max_hours / max_capital.")

    if errors:
        lines.append(f"Notes API : {'; '.join(errors[:2])}")
    if requests_remaining is not None:
        lines.append(f"Quota The Odds API restant ce mois : {requests_remaining} req.")
    lines.append("Rappel : verifier cotes LIVE avant clic | ZERO Cash Out | regles identiques.")

    msg = "\n".join(lines).strip()
    if len(msg) > 4000:
        msg = msg[:3950] + "\n...[tronque]"
    return msg


def send_telegram_message(token: str, chat_id: str, text: str, timeout: int = 15) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")


def resolve_sports(preset_or_csv: str) -> list[str]:
    val = preset_or_csv.strip()
    if val in SPORT_PRESETS:
        return list(SPORT_PRESETS[val])
    parts = [p.strip() for p in val.split(",") if p.strip()]
    return parts or list(SPORT_PRESETS["top_fr"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scanner Matched Betting ANJ -> Telegram (The Odds API v4).")
    p.add_argument("--mode", choices=("cash", "freebet", "fb-refund", "qualify"), default="cash")
    p.add_argument("--stake", type=float, default=100.0, help="Mise ou Freebet en EUR (defaut: 100).")
    p.add_argument(
        "--bonus-book",
        choices=("winamax_fr", "pmu_fr", "unibet_fr", "betclic_fr", "netbet_fr", "any_fr"),
        default="winamax_fr",
    )
    p.add_argument(
        "--hedge-book",
        choices=("any_fr", "winamax_fr", "pmu_fr", "unibet_fr", "betclic_fr", "netbet_fr"),
        default="any_fr",
    )
    p.add_argument("--sports", default="top_fr", help="Preset (top_fr, football, two_way, all) ou liste CSV.")
    p.add_argument("--include-totals", action="store_true", help="Scanner aussi Plus/Moins (+1 credit/sport).")
    p.add_argument("--include-spreads", action="store_true", help="Scanner aussi Handicaps .5 NBA/Foot (+1 credit/sport).")
    p.add_argument("--min-odds", type=float, default=None)
    p.add_argument("--max-odds", type=float, default=None)
    p.add_argument("--max-capital", type=float, default=600.0)
    p.add_argument("--min-trj", type=float, default=93.0)
    p.add_argument("--tau", type=float, default=0.70)
    p.add_argument("--round", dest="round_step", type=float, default=0.01)
    p.add_argument("--max-hours", type=int, default=120, help="Fenetre horaire max (defaut: 120h = 5 jours).")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="Afficher dans le terminal sans envoyer Telegram.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        print(
            "[ERREUR] Secret ODDS_API_KEY manquant. Creez une cle gratuite sur https://the-odds-api.com "
            "et ajoutez-la dans Settings -> Secrets -> Actions sous le nom ODDS_API_KEY.",
            file=sys.stderr,
        )
        return 2

    sports = resolve_sports(args.sports)
    market_list = ["h2h"]
    if args.include_totals:
        market_list.append("totals")
    if args.include_spreads:
        market_list.append("spreads")
    markets = ",".join(market_list)

    events_by_sport: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []
    requests_remaining: str | None = None

    for sport_key in sports:
        try:
            events, headers = fetch_odds_for_sport(api_key=api_key, sport_key=sport_key, markets=markets)
            events_by_sport[sport_key] = events
            if "x-requests-remaining" in headers:
                requests_remaining = headers["x-requests-remaining"]
        except RuntimeError as exc:
            errors.append(str(exc))

    candidates, fallback_candidates, stats = scan_candidates(
        events_by_sport=events_by_sport,
        mode=args.mode,
        stake=args.stake,
        bonus_book=args.bonus_book,
        hedge_book=args.hedge_book,
        min_odds=args.min_odds,
        max_odds=args.max_odds,
        max_capital=args.max_capital,
        min_trj=args.min_trj,
        tau=args.tau,
        round_step=args.round_step,
        max_hours=args.max_hours,
        top_n=args.top_n,
    )

    report = format_telegram_report(
        candidates=candidates,
        mode=args.mode,
        stake=args.stake,
        bonus_book=args.bonus_book,
        hedge_book=args.hedge_book,
        sports_scanned=sports,
        requests_remaining=requests_remaining,
        errors=errors or None,
        stats=stats,
        fallback_candidates=fallback_candidates,
        min_trj=args.min_trj,
    )
    print(report)

    if not args.dry_run:
        tg_token = (
            os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
            or os.environ.get("BOT_TOKEN", "").strip()
        )
        tg_chat = (
            os.environ.get("TELEGRAM_CHAT_ID", "").strip()
            or os.environ.get("CHAT_ID", "").strip()
        )
        if not tg_token or not tg_chat:
            print(
                "[ERREUR] Secrets Telegram manquants (BOT_TOKEN / CHAT_ID ou TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID).",
                file=sys.stderr,
            )
            return 3
        send_telegram_message(tg_token, tg_chat, report)
        print("\n[OK] Notification Telegram envoyee avec succes.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

