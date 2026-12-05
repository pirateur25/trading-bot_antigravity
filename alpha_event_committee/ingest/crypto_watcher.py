"""Layer 1 Niche #2 Watcher: Crypto DAO Governance & CEX Supply Shocks ($0 API cost).

Official primary sources (zero API keys, zero CAPTCHA):
  - Hyperliquid /info (metaAndAssetCtxs) -> live perp universe, vol24, OI, funding_hourly
  - Snapshot GraphQL (hub.snapshot.org/graphql) -> active/pending DAO governance proposals
  - DefiLlama Open API (api.llama.fi/overview/fees) -> real protocol revenue/fees
  - OKX v5 Announcements API (okx.com) -> official delisting notices
  - Bybit v5 Announcements API (api.bybit.com -> announcements.bybit.com) -> official delistings
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from alpha_event_committee.filters.deterministic_gate import verify_primary_provenance
from alpha_event_committee.ingest.http_client import RateLimitedHTTPClient
from alpha_event_committee.storage.db import CommitteeDB, utc_now_iso
from alpha_event_committee.storage.pit_archive import compute_oi_change_48h

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
SNAPSHOT_GRAPHQL_URL = "https://hub.snapshot.org/graphql"
DEFILLAMA_FEES_URL = "https://api.llama.fi/overview/fees?excludeTotalDataChart=true&excludeTotalDataChartBreakdown=true"
OKX_DELIST_URL = "https://www.okx.com/api/v5/support/announcements?annType=announcements-delistings"
BYBIT_DELIST_URL = "https://api.bybit.com/v5/announcements/index?locale=en-US&type=delistings&limit=20"

# Curated Snapshot DAO spaces mapped to their Hyperliquid native perp coin & DefiLlama slug
DAO_SPACE_MAP: Dict[str, Dict[str, str]] = {
    "uniswapgovernance.eth": {"coin": "UNI", "llama": "uniswap"},
    "aavedao.eth": {"coin": "AAVE", "llama": "aave"},
    "arbitrumfoundation.eth": {"coin": "ARB", "llama": "arbitrum"},
    "ens.eth": {"coin": "ENS", "llama": "ens"},
    "lido-snapshot.eth": {"coin": "LDO", "llama": "lido"},
    "gmx.eth": {"coin": "GMX", "llama": "gmx"},
    "pendle.eth": {"coin": "PENDLE", "llama": "pendle"},
    "ethena.eth": {"coin": "ENA", "llama": "ethena"},
    "curve.eth": {"coin": "CRV", "llama": "curve-dex"},
    "morpho.eth": {"coin": "MORPHO", "llama": "morpho"},
    "dydxgov.eth": {"coin": "DYDX", "llama": "dydx"},
    "eigenlayer.eth": {"coin": "EIGEN", "llama": "eigenlayer"},
    "jupiterspace.eth": {"coin": "JUP", "llama": "jupiter"},
}

TREASURY_CATALYST_RE = re.compile(
    r"\b(fee[\s\-]?switch|buyback|burn|revenue[\s\-]?shar|treasury|inflation|emission|staking reward|tokenomic|dividend)\b",
    re.IGNORECASE,
)

DELIST_KEYWORD_RE = re.compile(
    r"\b(delist|delisting|monitoring tag|removal|suspend trading|cease trading)\b",
    re.IGNORECASE,
)

TOKEN_WORD_RE = re.compile(r"\b([A-Z0-9]{2,14})\b")

SNAPSHOT_QUERY = """
query RecentProposals($spaces: [String!], $first: Int!) {
  proposals(
    first: $first,
    skip: 0,
    where: { space_in: $spaces },
    orderBy: "created",
    orderDirection: desc
  ) {
    id
    title
    body
    choices
    start
    end
    created
    state
    author
    space { id name }
  }
}
"""


@dataclass(frozen=True)
class PerpMarketSnapshot:
    coin: str
    mark_px: float
    vol24_usd: float
    oi_usd: float
    funding_hourly: float


def parse_hl_meta_and_ctxs(payload: Any) -> Dict[str, PerpMarketSnapshot]:
    """Parse Hyperliquid metaAndAssetCtxs into coin -> PerpMarketSnapshot."""
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("Malformed Hyperliquid metaAndAssetCtxs response")
    meta, ctxs = payload[0], payload[1]
    out: Dict[str, PerpMarketSnapshot] = {}
    for u, c in zip(meta.get("universe", []), ctxs):
        coin = str(u.get("name", "")).strip()
        if not coin:
            continue
        mark = float(c.get("markPx") or 0.0)
        oi_coins = float(c.get("openInterest") or 0.0)
        out[coin] = PerpMarketSnapshot(
            coin=coin,
            mark_px=mark,
            vol24_usd=float(c.get("dayNtlVlm") or 0.0),
            oi_usd=round(oi_coins * mark, 2),
            funding_hourly=float(c.get("funding") or 0.0),
        )
    return out


def classify_dao_proposal_subtype(title: str, body: str) -> Optional[str]:
    """Return FEE_SWITCH or BUYBACK_BURN if proposal has treasury/revenue impact, else None."""
    txt = f"{title}\n{body}"
    if not TREASURY_CATALYST_RE.search(txt):
        return None
    if re.search(r"\b(buyback|burn|inflation|emission)\b", txt, re.IGNORECASE):
        return "BUYBACK_BURN"
    return "FEE_SWITCH"


def extract_hl_mentioned_coins(text: str, hl_coins: set[str]) -> List[str]:
    """Identify Hyperliquid native perp tickers explicitly mentioned in a CEX notice."""
    ignore = {"USD", "USDT", "USDC", "PERP", "OKX", "VIP", "DEC", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "UTC", "AND", "FOR", "THE", "ALL"}
    found: List[str] = []
    for m in TOKEN_WORD_RE.finditer(text or ""):
        raw = m.group(1)
        candidates = [raw]
        for suffix in ("USDT", "USDC", "PERP", "USD"):
            if raw.endswith(suffix) and len(raw) > len(suffix) + 1:
                candidates.append(raw[: -len(suffix)])
        for sym in candidates:
            if sym in ignore:
                continue
            if sym in hl_coins and sym not in found:
                found.append(sym)
                break
    return found


def _epoch_to_utc_iso(ts: int) -> str:
    sec = int(ts)
    if sec > 10_000_000_000:  # milliseconds
        sec = sec // 1000
    return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CryptoEventWatcher:
    """Rate-limited Point-in-Time collector for Hyperliquid + Snapshot DAO + DefiLlama + CEX Delistings."""

    def __init__(
        self,
        prereg: Dict[str, Any],
        http_client: Optional[RateLimitedHTTPClient] = None,
    ) -> None:
        self.prereg = prereg
        self.http = http_client or RateLimitedHTTPClient(rate_per_sec=2.0)

    def fetch_hl_perps(self) -> Dict[str, PerpMarketSnapshot]:
        raw = self.http.post_json(HL_INFO_URL, {"type": "metaAndAssetCtxs"})
        return parse_hl_meta_and_ctxs(raw)

    def fetch_defillama_fees_map(self) -> Dict[str, Dict[str, float]]:
        """Map DefiLlama protocol slug -> {fees_24h, fees_30d} (0 USD Open API)."""
        raw = self.http.get_json(DEFILLAMA_FEES_URL)
        out: Dict[str, Dict[str, float]] = {}
        for p in raw.get("protocols", []):
            slug = str(p.get("slug") or p.get("name") or "").lower().strip()
            if not slug:
                continue
            out[slug] = {
                "fees_24h_usd": float(p.get("total24h") or 0.0),
                "fees_30d_usd": float(p.get("total30d") or 0.0),
            }
        return out

    def fetch_snapshot_proposals(
        self,
        spaces: Optional[List[str]] = None,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        target_spaces = spaces or sorted(DAO_SPACE_MAP.keys())
        resp = self.http.post_json(
            SNAPSHOT_GRAPHQL_URL,
            {
                "query": SNAPSHOT_QUERY,
                "variables": {"spaces": target_spaces, "first": limit},
            },
        )
        return list(resp.get("data", {}).get("proposals", []) or [])

    def fetch_cex_delistings(self) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Fetch official OKX & Bybit delisting notices (best-effort, zero API key)."""
        notices: List[Dict[str, Any]] = []
        errors: List[str] = []

        # OKX v5 Announcements
        try:
            okx_raw = self.http.get_json(OKX_DELIST_URL)
            for grp in okx_raw.get("data", []) or []:
                for item in grp.get("details", []) or []:
                    title = str(item.get("title") or "").strip()
                    url = str(item.get("url") or "").strip()
                    ptime = item.get("pTime") or item.get("businessPTime")
                    if title and url and ptime and DELIST_KEYWORD_RE.search(title):
                        notices.append({
                            "exchange": "OKX",
                            "title": title,
                            "body": title,
                            "url": url,
                            "published_utc": _epoch_to_utc_iso(int(ptime)),
                        })
        except Exception as exc:
            errors.append(f"OKX_DELIST_ERR: {exc}")

        # Bybit v5 Announcements
        try:
            bybit_raw = self.http.get_json(BYBIT_DELIST_URL)
            for item in (bybit_raw.get("result") or {}).get("list", []) or []:
                title = str(item.get("title") or "").strip()
                desc = str(item.get("description") or "").strip()
                url = str(item.get("url") or "").strip()
                ptime = item.get("publishTime") or item.get("dateTimestamp")
                if title and url and ptime and DELIST_KEYWORD_RE.search(f"{title} {desc}"):
                    notices.append({
                        "exchange": "BYBIT",
                        "title": title,
                        "body": f"{title}\n{desc}",
                        "url": url,
                        "published_utc": _epoch_to_utc_iso(int(ptime)),
                    })
        except Exception as exc:
            errors.append(f"BYBIT_DELIST_ERR: {exc}")

        return notices, errors

    def collect_into_db(
        self,
        db: CommitteeDB,
        *,
        hl_snapshots_jsonl: Optional[Path] = None,
        include_cex_delistings: bool = True,
    ) -> Dict[str, Any]:
        errors: List[str] = []
        collected_events: List[Dict[str, Any]] = []
        hl_map = self.fetch_hl_perps()
        try:
            fees_map = self.fetch_defillama_fees_map()
        except Exception as exc:
            fees_map = {}
            errors.append(f"DEFILLAMA_FEES_ERR: {exc}")

        proposals = self.fetch_snapshot_proposals()
        inserted = 0
        catalyst_matched = 0
        rejected_provenance = 0
        ingested_now = utc_now_iso()

        # 1. DAO Governance proposals (Snapshot)
        for prop in proposals:
            if str(prop.get("state") or "").lower() not in {"active", "pending"}:
                continue
            space_id = str((prop.get("space") or {}).get("id") or "").strip()
            mapping = DAO_SPACE_MAP.get(space_id)
            if not mapping:
                continue
            title = str(prop.get("title") or "")
            body = str(prop.get("body") or "")
            subtype = classify_dao_proposal_subtype(title, body)
            if subtype is None:
                continue
            catalyst_matched += 1

            prop_id = str(prop.get("id") or "").strip()
            source_url = f"https://snapshot.org/#/{space_id}/proposal/{prop_id}"
            published_utc = _epoch_to_utc_iso(int(prop.get("created") or 0))

            prov = verify_primary_provenance(
                niche="CRYPTO_DAO_GOV",
                source_url=source_url,
                published_utc=published_utc,
                allowlist=self.prereg["primary_source_allowlist"],
            )
            if not prov.passed:
                rejected_provenance += 1
                continue

            coin = mapping["coin"]
            perp = hl_map.get(coin)
            llama_fees = fees_map.get(mapping["llama"], {})
            oi_chg_48h = (
                compute_oi_change_48h(hl_snapshots_jsonl, coin, perp.oi_usd)
                if (hl_snapshots_jsonl and perp)
                else None
            )
            event_id = hashlib.sha256(f"SNAPSHOT:{prop_id}".encode("utf-8")).hexdigest()
            meta = {
                "space_id": space_id,
                "proposal_id": prop_id,
                "event_subtype": subtype,
                "state": prop.get("state"),
                "end_utc": _epoch_to_utc_iso(int(prop.get("end") or 0)),
                "hl_listed": perp is not None,
                "hl_mark_px": perp.mark_px if perp else None,
                "hl_vol24_usd": perp.vol24_usd if perp else None,
                "hl_oi_usd": perp.oi_usd if perp else None,
                "hl_funding_hourly": perp.funding_hourly if perp else None,
                "hl_oi_change_48h_pct": oi_chg_48h,
                "defillama_fees_24h_usd": llama_fees.get("fees_24h_usd"),
                "defillama_fees_30d_usd": llama_fees.get("fees_30d_usd"),
            }
            raw_text = f"TITLE: {title}\n\n{body}"
            is_new = db.insert_raw_event(
                event_id=event_id,
                niche="CRYPTO_DAO_GOV",
                source_type="SNAPSHOT_PROPOSAL",
                source_url=source_url,
                entity_ticker=coin,
                published_utc=published_utc,
                ingested_utc=ingested_now,
                raw_text=raw_text,
                metadata=meta,
            )
            if is_new:
                inserted += 1
                collected_events.append({
                    "event_id": event_id,
                    "niche": "CRYPTO_DAO_GOV",
                    "source_type": "SNAPSHOT_PROPOSAL",
                    "source_url": source_url,
                    "entity_ticker": coin,
                    "published_utc": published_utc,
                    "ingested_utc": ingested_now,
                    "raw_text": raw_text,
                    "metadata": meta,
                })

        # 2. Official CEX Delistings / Monitoring Tags (OKX + Bybit)
        cex_scanned = 0
        cex_inserted = 0
        if include_cex_delistings:
            notices, cex_errs = self.fetch_cex_delistings()
            errors.extend(cex_errs)
            cex_scanned = len(notices)
            hl_coins = set(hl_map.keys())
            for n in notices:
                prov = verify_primary_provenance(
                    niche="CRYPTO_SUPPLY_SHOCK",
                    source_url=n["url"],
                    published_utc=n["published_utc"],
                    allowlist=self.prereg["primary_source_allowlist"],
                )
                if not prov.passed:
                    rejected_provenance += 1
                    continue
                mentioned = extract_hl_mentioned_coins(n["body"], hl_coins)
                primary_coin = mentioned[0] if mentioned else None
                perp = hl_map.get(primary_coin) if primary_coin else None
                oi_chg_48h = (
                    compute_oi_change_48h(hl_snapshots_jsonl, primary_coin, perp.oi_usd)
                    if (hl_snapshots_jsonl and primary_coin and perp)
                    else None
                )
                event_id = hashlib.sha256(f"CEX:{n['exchange']}:{n['url']}".encode("utf-8")).hexdigest()
                meta = {
                    "exchange": n["exchange"],
                    "event_subtype": "CEX_CAUTION",
                    "hl_mentioned_coins": mentioned,
                    "hl_listed": perp is not None,
                    "hl_mark_px": perp.mark_px if perp else None,
                    "hl_vol24_usd": perp.vol24_usd if perp else None,
                    "hl_oi_usd": perp.oi_usd if perp else None,
                    "hl_funding_hourly": perp.funding_hourly if perp else None,
                    "hl_oi_change_48h_pct": oi_chg_48h,
                }
                is_new = db.insert_raw_event(
                    event_id=event_id,
                    niche="CRYPTO_SUPPLY_SHOCK",
                    source_type=f"{n['exchange']}_DELISTING",
                    source_url=n["url"],
                    entity_ticker=primary_coin,
                    published_utc=n["published_utc"],
                    ingested_utc=ingested_now,
                    raw_text=n["body"],
                    metadata=meta,
                )
                if is_new:
                    cex_inserted += 1
                    collected_events.append({
                        "event_id": event_id,
                        "niche": "CRYPTO_SUPPLY_SHOCK",
                        "source_type": f"{n['exchange']}_DELISTING",
                        "source_url": n["url"],
                        "entity_ticker": primary_coin,
                        "published_utc": n["published_utc"],
                        "ingested_utc": ingested_now,
                        "raw_text": n["body"],
                        "metadata": meta,
                    })

        return {
            "hl_perps_loaded": len(hl_map),
            "hl_perps_map": hl_map,
            "proposals_scanned": len(proposals),
            "catalyst_matched": catalyst_matched,
            "inserted_new": inserted,
            "cex_notices_scanned": cex_scanned,
            "cex_inserted_new": cex_inserted,
            "rejected_provenance": rejected_provenance,
            "errors": errors,
            "new_events": collected_events,
        }
